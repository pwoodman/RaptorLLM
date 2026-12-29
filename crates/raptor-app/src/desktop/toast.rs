use eframe::egui::{self, Color32};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Severity {
    Success,
    Warning,
    Error,
}

struct Toast {
    text: String,
    severity: Severity,
    until: Instant,
}

#[derive(Default)]
pub(super) struct Toasts {
    items: Vec<Toast>,
    last_error: String,
    last_warning: String,
    last_notice: String,
}

impl Toasts {
    fn observe_one(items: &mut Vec<Toast>, previous: &mut String, text: &str, severity: Severity, now: Instant) {
        if text != previous.as_str() {
            *previous = text.to_owned();
            if !text.is_empty() {
                let seconds = match severity {
                    Severity::Success => 4,
                    Severity::Warning => 7,
                    Severity::Error => 8,
                };
                items.push(Toast {
                    text: text.to_owned(),
                    severity,
                    until: now + Duration::from_secs(seconds),
                });
                if items.len() > 4 {
                    items.remove(0);
                }
            }
        }
    }

    pub fn observe(&mut self, error: &str, warning: &str, notice: &str, now: Instant) {
        Self::observe_one(&mut self.items, &mut self.last_error, error, Severity::Error, now);
        Self::observe_one(&mut self.items, &mut self.last_warning, warning, Severity::Warning, now);
        Self::observe_one(&mut self.items, &mut self.last_notice, notice, Severity::Success, now);
        self.items.retain(|toast| toast.until > now);
    }

    pub fn show(&mut self, ctx: &egui::Context, now: Instant) {
        self.items.retain(|toast| toast.until > now);
        if self.items.is_empty() {
            return;
        }
        egui::Area::new("operation-toasts".into())
            .anchor(egui::Align2::RIGHT_TOP, [-16., 16.])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(320.);
                for toast in &self.items {
                    let (title, color) = match toast.severity {
                        Severity::Success => ("Done", Color32::from_rgb(126, 235, 220)),
                        Severity::Warning => ("Warning", Color32::LIGHT_YELLOW),
                        Severity::Error => ("Error", Color32::LIGHT_RED),
                    };
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.colored_label(color, title);
                        ui.label(&toast.text);
                    });
                    ctx.request_repaint_after(toast.until.saturating_duration_since(now));
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toasts_are_deduplicated_and_expire_by_severity() {
        let mut toasts = Toasts::default();
        let now = Instant::now();
        toasts.observe("error", "warning", "done", now);
        toasts.observe("error", "warning", "done", now);
        assert_eq!(toasts.items.len(), 3);
        toasts.observe("error", "warning", "done", now + Duration::from_secs(5));
        assert_eq!(toasts.items.len(), 2);
        toasts.observe("error", "warning", "done", now + Duration::from_secs(9));
        assert!(toasts.items.is_empty());
    }
}
