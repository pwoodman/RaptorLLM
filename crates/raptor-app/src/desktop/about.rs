use eframe::egui;

const CREDIT: &str = "RaptorLLM is built on the Ocak inference engine by Mechres, used under the MIT License. RaptorLLM is an independent product and is not affiliated with or endorsed by the upstream authors. Portions copyright (c) 2026 Mechres.";
const UPSTREAM: &str = "https://github.com/Mechres/ocak";

#[derive(Default)]
pub struct AboutState {
    pub about_open: bool,
    pub credits_open: bool,
    pub licenses_open: bool,
    backend: Option<&'static str>,
    drive_version: Option<String>,
}

impl AboutState {
    pub fn update_status(&mut self, status: &serde_json::Value) {
        self.backend = match status["active"]["backend"].as_str().map(str::to_ascii_lowercase).as_deref() {
            Some("vulkan" | "vk" | "native-vulkan") => Some("Vulkan"),
            Some("hip" | "native-hip") => Some("HIP"),
            Some("cpu" | "native-cpu" | "cpu-avx2") => Some("CPU"),
            Some(s) if s.starts_with("cpu (") && s.ends_with(')') => Some("CPU"),
            Some(s) if (s.starts_with("cpu-xing4 (") || s.starts_with("cpu-inkling (")) && s.ends_with(')') => Some("CPU"),
            Some(s) if s.starts_with("xing4-hybrid (") && s.ends_with(')') => Some("Hybrid (GPU use unverified)"),
            Some(s) if s.starts_with("vulkan-inkling-1sub (") && s.ends_with(')') => Some("Hybrid (GPU use unverified)"),
            Some(s) if s.starts_with("vulkan (") && s.ends_with(')') => Some("Vulkan"),
            Some(s) if s.starts_with("hip (") && s.ends_with(')') => Some("HIP"),
            _ => None,
        };
        self.drive_version = status["drive_version"]
            .as_str()
            .filter(|s| !s.is_empty() && s.len() <= 32 && s.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b'-'))
            .map(str::to_owned);
    }
}

pub fn show(ctx: &egui::Context, state: &mut AboutState) {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if state.licenses_open {
            state.licenses_open = false;
        } else if state.credits_open {
            state.credits_open = false;
        } else {
            state.about_open = false;
        }
    }
    let mut about_open = state.about_open;
    egui::Window::new("About RaptorLLM")
        .open(&mut about_open)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.heading(format!("RaptorLLM {}", raptor_engine::release_version()));
            ui.label(format!(
                "Engine {} · Drive {}",
                raptor_engine::release_version(),
                state.drive_version.as_deref().unwrap_or("unavailable")
            ));
            ui.label(format!(
                "Active backend: {} · Built: {}",
                state.backend.unwrap_or("unavailable"),
                raptor_engine::build_backends()
            ));
            ui.label("MIT License");
            if ui.button("View credits").clicked() {
                state.credits_open = true;
            }
            if ui.button("View third-party licenses").clicked() {
                state.licenses_open = true;
            }
            if ui.button("Copy diagnostics").clicked() {
                ui.ctx().copy_text(format!(
                    "RaptorLLM {}\nEngine {}\nDrive {}\nActive backend: {}\nBuilt backends: {}",
                    raptor_engine::release_version(),
                    raptor_engine::release_version(),
                    state.drive_version.as_deref().unwrap_or("unavailable"),
                    state.backend.unwrap_or("unavailable"),
                    raptor_engine::build_backends()
                ));
            }
            if ui.button("Close").clicked() {
                state.about_open = false;
            }
        });
    state.about_open &= about_open;
    let mut credits_open = state.credits_open;
    egui::Window::new("Credits")
        .open(&mut credits_open)
        .collapsible(false)
        .show(ctx, |ui| {
            ui.label(CREDIT);
            let _ = ui.selectable_label(false, UPSTREAM);
            if ui.button("Copy upstream URL").clicked() {
                ui.ctx().copy_text(UPSTREAM.to_owned());
            }
        });
    state.credits_open &= credits_open;
    let mut licenses_open = state.licenses_open;
    egui::Window::new("Licenses")
        .open(&mut licenses_open)
        .collapsible(false)
        .show(ctx, |ui| {
            let notices = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|parent| parent.join("THIRD-PARTY-LICENSES.txt")))
                .and_then(|p| std::fs::read_to_string(p).ok())
                .or_else(|| std::fs::read_to_string("/usr/share/doc/raptorllm/THIRD-PARTY-LICENSES.txt").ok());
            let text = notices
                .as_deref()
                .unwrap_or("Third-party notices were not found in this installation. The project license follows.");
            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                ui.add(egui::Label::new(text).selectable(true));
                if notices.is_none() {
                    ui.add(egui::Label::new(include_str!("../../../../LICENSE")).selectable(true));
                }
            });
        });
    state.licenses_open &= licenses_open;
}

/// Returns true only when the user continues. Persistence belongs to the shell.
pub fn show_welcome(ctx: &egui::Context, state: &mut AboutState) -> bool {
    let mut continued = false;
    egui::Window::new("Welcome to RaptorLLM")
        .collapsible(false)
        .resizable(false)
        .show(ctx, |ui| {
            ui.label("RaptorLLM runs models locally with a native Rust window.");
            ui.label(CREDIT);
            ui.horizontal(|ui| {
                if ui.button("View credits").clicked() {
                    state.credits_open = true;
                }
                if ui.button("View licenses").clicked() {
                    state.licenses_open = true;
                }
                if ui.button("Continue").clicked() {
                    continued = true;
                }
            });
        });
    continued
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_classifies_executor_names_without_exposing_descriptors() {
        let mut state = AboutState::default();
        for (name, expected) in [
            ("vulkan (NVIDIA device)", Some("Vulkan")),
            ("Vulkan (qwen4exp)", Some("Vulkan")),
            ("HIP (AMD device, gfx1100)", Some("HIP")),
            ("cpu-avx2", Some("CPU")),
            ("CPU (qwen4exp reference)", Some("CPU")),
            ("cpu-xing4 (gpu_moe=0, cpu_moe=4)", Some("CPU")),
            ("cpu-inkling (cpu_moe=4)", Some("CPU")),
            ("xing4-hybrid (gpu_moe=0, cpu_moe=4)", Some("Hybrid (GPU use unverified)")),
            (
                "vulkan-inkling-1sub (device, gpu_moe=1, cpu_moe=2)",
                Some("Hybrid (GPU use unverified)"),
            ),
            ("vulkan-ish", None),
            ("hip (unterminated", None),
            ("/private/file", None),
        ] {
            state.update_status(&serde_json::json!({"active": {"backend": name}}));
            assert_eq!(state.backend, expected, "{name}");
        }
    }

    #[test]
    fn status_whitelist_and_headless_dialog_render() {
        let mut state = AboutState::default();
        state.update_status(&serde_json::json!({
            "active": {"backend": "vulkan", "id": "private-model"},
            "drive_version": "1.6.0",
            "path": "/private/file"
        }));
        assert_eq!(state.backend, Some("Vulkan"));
        assert_eq!(state.drive_version.as_deref(), Some("1.6.0"));
        state.about_open = true;
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| show(ctx, &mut state));
        state.update_status(&serde_json::json!({"active": {"backend": "/private/file"}, "drive_version": "/private/file"}));
        assert_eq!(state.backend, None);
        assert_eq!(state.drive_version, None);
    }
}
