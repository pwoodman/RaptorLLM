//! A separate lock file stays valid when compaction replaces the journal.
//! Keep disk I/O on the writer thread and never compact from a stale server snapshot.
use super::{Log, Row, LIMIT};
use std::{
    collections::{HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};
use uuid::Uuid;

pub fn directory() -> Option<PathBuf> {
    let absolute = |name| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    if let Some(dir) = absolute("RAPTORLLM_STATE_DIR") {
        return Some(dir);
    }
    #[cfg(windows)]
    let root = absolute("LOCALAPPDATA").or_else(|| std::env::home_dir().map(|p| p.join("AppData/Local")));
    #[cfg(not(windows))]
    let root = absolute("XDG_STATE_HOME").or_else(|| std::env::home_dir().map(|p| p.join(".local/state")));
    root.map(|p| p.join("RaptorLLM"))
}

type Rows = VecDeque<Arc<Row>>;

pub(super) struct Journal {
    path: PathBuf,
    stamp: Option<(u64, SystemTime)>,
    rows: Rows,
    count: usize,
}

fn stamp(path: &Path) -> io::Result<Option<(u64, SystemTime)>> {
    match fs::metadata(path) {
        Ok(meta) => Ok(Some((meta.len(), meta.modified()?))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn read(path: &Path) -> io::Result<(Rows, usize)> {
    let mut rows = Rows::new();
    let mut count = 0;
    for line in BufReader::new(File::open(path)?).split(b'\n') {
        let line = line?;
        count += 1;
        if let Ok(row) = serde_json::from_slice::<Row>(&line) {
            if rows.len() == LIMIT {
                rows.pop_front();
            }
            rows.push_back(Arc::new(row));
        }
    }
    Ok((rows, count))
}

fn write(file: File, rows: &Rows) -> io::Result<()> {
    let mut out = io::BufWriter::new(file);
    for row in rows {
        serde_json::to_writer(&mut out, row)?;
        writeln!(out)?;
    }
    out.flush()
}

impl Journal {
    pub(super) fn new(dir: PathBuf) -> Self {
        Self {
            path: dir.join("traces.jsonl"),
            stamp: None,
            rows: Rows::new(),
            count: 0,
        }
    }

    fn replace(&mut self, rows: &Rows) -> io::Result<()> {
        let tmp = self.path.with_extension(format!("{}.tmp", Uuid::new_v4()));
        let file = File::create_new(&tmp)?;
        if let Err(err) = write(file, rows).and_then(|_| fs::rename(&tmp, &self.path)) {
            let _ = fs::remove_file(tmp);
            return Err(err);
        }
        self.count = rows.len();
        Ok(())
    }

    // Leave old journals intact. UUIDs identify the same turn across copied model folders.
    fn import(&mut self, dirs: &[PathBuf]) -> io::Result<()> {
        let mut rows = self.rows.clone();
        let mut ids: HashSet<_> = rows.iter().map(|r| r.id.clone()).collect();
        for dir in dirs {
            match read(&dir.join(".raptorllm-traces.jsonl")) {
                Ok((legacy, _)) => rows.extend(legacy.into_iter().filter(|r| ids.insert(r.id.clone()))),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(err) => tracing::warn!(%err, "could not read legacy inference history"),
            }
        }
        if rows.len() != self.rows.len() {
            rows.make_contiguous().sort_by_key(|r| r.timestamp);
            rows.drain(..rows.len().saturating_sub(LIMIT));
            if rows.iter().map(|r| &r.id).ne(self.rows.iter().map(|r| &r.id)) {
                self.replace(&rows)?;
                self.rows = rows;
            }
        }
        Ok(())
    }

    pub(super) fn sync(&mut self, log: &Mutex<Log>, legacy: &[PathBuf]) -> io::Result<()> {
        if legacy.is_empty() && log.lock().unwrap().pending.is_empty() && stamp(&self.path)? == self.stamp {
            return Ok(());
        }
        fs::create_dir_all(self.path.parent().unwrap())?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.path.with_extension("lock"))?;
        lock.lock()?;
        let current = stamp(&self.path)?;
        let changed = current != self.stamp;
        let mut known = HashSet::new();
        if changed {
            known.extend(self.rows.iter().map(|r| r.id.clone()));
            (self.rows, self.count) = if current.is_some() { read(&self.path)? } else { (Rows::new(), 0) };
        }
        if !legacy.is_empty() {
            if let Err(err) = self.import(legacy) {
                tracing::warn!(%err, "could not import legacy inference history");
            }
        }
        let (mut pending, queued) = {
            let mut log = log.lock().unwrap();
            if changed || !legacy.is_empty() {
                // Preserve the UI's append cursor, including local rows awaiting their write.
                known.extend(log.pending.iter().map(|r| r.id.clone()));
                for row in &self.rows {
                    if known.insert(row.id.clone()) {
                        log.push(row.clone());
                    }
                }
                // A previous failed append can have written a complete prefix.
                if !log.pending.is_empty() {
                    let saved: HashSet<_> = self.rows.iter().map(|r| &r.id).collect();
                    log.pending.retain(|r| !saved.contains(&r.id));
                }
            }
            (log.pending.clone(), log.pending.len())
        };
        if let Some(last) = pending.back().cloned() {
            if self.count + queued > LIMIT + 1024 {
                let mut rows = self.rows.clone();
                rows.append(&mut pending);
                rows.drain(..rows.len().saturating_sub(LIMIT));
                self.replace(&rows)?;
                self.rows = rows;
            } else {
                let mut file = OpenOptions::new().create(true).append(true).read(true).open(&self.path)?;
                // Terminate a partial line left by an interrupted process before appending.
                if file.metadata()?.len() != 0 {
                    use std::io::{Read, Seek, SeekFrom};
                    file.seek(SeekFrom::End(-1))?;
                    let mut last = [0];
                    file.read_exact(&mut last)?;
                    if last != *b"\n" {
                        writeln!(file)?;
                    }
                }
                write(file, &pending)?;
                self.count += queued;
                self.rows.append(&mut pending);
                self.rows.drain(..self.rows.len().saturating_sub(LIMIT));
            }
            let mut log = log.lock().unwrap();
            if let Some(end) = log.pending.iter().rposition(|r| r.id == last.id) {
                log.pending.drain(..=end);
            }
        }
        self.stamp = stamp(&self.path)?;
        Ok(())
    }
}
