//! Native controls consume a single immutable window description. Frame
//! commands never borrow or retain the renderer, event queue or chat store.
use super::{Desktop, Job, Page};

#[derive(serde::Deserialize)]
pub(super) struct Layout {
    pub window: [u32; 7],
    pub nav: [usize; 7],
    pub labels: [String; 7],
    pub palette: [usize; 6],
    pub idle: [u64; 5],
    pub timers: [String; 5],
    pub colors: [u32; 8],
    #[cfg(feature = "blood")]
    pub icons: [Vec<Vec<i32>>; 7],
    pub dialogs: [String; 3],
    pub tasks: [String; 4],
}

const PAGES: [Page; 7] = [
    Page::Chat,
    Page::Library,
    Page::Hub,
    Page::Downloads,
    Page::Activity,
    Page::Settings,
    Page::Workflows,
];

pub(super) fn pages(ids: &[usize]) -> impl Iterator<Item = (Page, &'static str)> + '_ {
    ids.iter().map(|&id| (PAGES[id], layout().labels[id].as_str()))
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_interface(out: *mut u8, len: usize) -> usize;
    fn raptor_desktop_next(after: u32, state: u32) -> u32;
    fn raptor_workspace(page: u32, busy: u32, models: usize, transfers: usize, badge: &mut usize) -> u32;
}

pub(super) fn layout() -> &'static Layout {
    static LAYOUT: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
    LAYOUT.get_or_init(|| {
        #[cfg(feature = "blood")]
        {
            let mut out = [0u8; 2048];
            let n = raptor_blood::checked(unsafe { raptor_interface(out.as_mut_ptr(), out.len()) });
            serde_json::from_slice(&out[..n]).expect("Blood desktop interface")
        }
        #[cfg(not(feature = "blood"))]
        Layout {
            window: [1180, 780, 800, 570, 218, 14, 20],
            nav: [0, 2, 1, 3, 4, 6, 5],
            dialogs: ["conversation.md", "raptor-run.json", "raptor-diagnostics.json"].map(String::from),
            tasks: ["General chat", "Coding", "Reasoning", "Vision"].map(String::from),
            palette: [0, 1, 2, 4, 6, 5],
            labels: [
                "Chat",
                "My models",
                "Model Hub",
                "Downloads",
                "Performance",
                "Settings",
                "Workflows",
            ]
            .map(String::from),
            idle: [0, 300, 900, 1800, 3600],
            timers: ["Never", "5 min", "15 min (default)", "30 min", "1 hour"].map(String::from),
            colors: [0x0a151f, 0x1c4146, 0x1b2b37, 0x293f4c, 0x274e51, 0x233947, 0xefeffb, 0x6d9da9],
        }
    })
}

pub(super) struct Access {
    pub switch: bool,
    pub ready: bool,
    pub commands: bool,
    pub history: bool,
    pub badge: usize,
}

fn workspace(page: Page, busy: u32, models: usize, transfers: usize) -> Access {
    #[cfg(feature = "blood")]
    {
        let mut badge = 0;
        let flags = raptor_blood::checked(unsafe { raptor_workspace(page as u32, busy, models, transfers, &mut badge) });
        Access {
            switch: flags & 1 != 0,
            ready: flags & 2 != 0,
            commands: flags & 4 != 0,
            history: flags & 8 != 0,
            badge,
        }
    }
    #[cfg(not(feature = "blood"))]
    Access {
        switch: busy & 63 == 0,
        ready: page == Page::Activity || busy & 974 == 0,
        commands: busy & 1599 == 0,
        history: busy & 1024 == 0,
        badge: match page {
            Page::Library => models,
            Page::Downloads => transfers,
            _ => 0,
        },
    }
}

impl Desktop {
    pub(super) fn access(&self, page: Page, models: usize, transfers: usize) -> Access {
        let workflow = self.workflows.is_active() || self.workflow_dispatch.is_some();
        let states = [
            self.save_failed,
            self.busy(Job::Chat),
            self.busy(Job::Save),
            self.busy(Job::Prepare),
            self.busy(Job::OpenChat),
            self.switch.is_some(),
            self.busy(Job::Drive),
            self.busy(Job::DriveCheck),
            self.busy(Job::Search),
            self.busy(Job::Update),
            workflow,
        ];
        let busy = states.iter().rev().fold(0u32, |v, &b| (v << 1) | u32::from(b));
        workspace(page, busy, models, transfers)
    }

    pub(super) fn frame_next(&self, after: u32) -> u32 {
        let workflow = self.workflows.is_active() || self.workflow_dispatch.is_some();
        let can_switch = matches!(after, 4 | 5) && self.can_switch_chat();
        #[cfg(feature = "blood")]
        {
            let state =
                u32::from(workflow) | (u32::from(can_switch) << 1) | (u32::from(self.sidebar) << 2) | (u32::from(self.welcome_open) << 3);
            raptor_blood::checked(unsafe { raptor_desktop_next(after, state) })
        }
        #[cfg(not(feature = "blood"))]
        (after + 1..=16)
            .find(|id| match id {
                3 | 14 => !workflow,
                5 | 6 => !workflow && can_switch,
                8 => self.sidebar,
                12 => self.welcome_open,
                _ => true,
            })
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_and_navigation_are_consistent() {
        let info = layout();
        #[cfg(feature = "blood")]
        for icon in &info.icons {
            assert!(!icon.is_empty());
            for path in icon {
                assert!(path.len() == 3 || (path.len() >= 4 && path.len() % 2 == 0));
            }
        }
        let mut ids = info.nav;
        ids.sort();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6]);
        for (page, label) in pages(&info.palette) {
            assert_eq!(label, info.labels[page as usize]);
        }
        assert_eq!(workspace(Page::Downloads, 0, 2, 3).badge, 3);
        assert_eq!(workspace(Page::Library, 0, 2, 3).badge, 2);
        for mask in 0..2048 {
            let a = workspace(Page::Chat, mask, 0, 0);
            assert_eq!(a.switch, mask & 63 == 0);
            assert_eq!(a.ready, mask & (2 | 4 | 8 | 64 | 128 | 256 | 512) == 0);
            assert_eq!(a.commands, a.switch && mask & (512 | 1024) == 0);
            assert_eq!(a.history, mask & 1024 == 0);
            assert!(workspace(Page::Activity, mask, 0, 0).ready);
        }
    }
}
