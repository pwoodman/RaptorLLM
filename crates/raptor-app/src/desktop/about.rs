use eframe::egui;

#[derive(Default)]
pub struct AboutState {
    pub about_open: bool,
    pub licenses_open: bool,
    backend: Option<&'static str>,
    drive_version: Option<String>,
}

impl AboutState {
    pub fn update_status(&mut self, status: &serde_json::Value) {
        #[cfg(feature = "blood")]
        {
            unsafe extern "C" {
                fn raptor_backend_label(data: *const u8, len: usize) -> u8;
                fn raptor_display_version(data: *const u8, len: usize) -> bool;
            }
            let name = status["active"]["backend"].as_str().unwrap_or_default();
            self.backend = match raptor_blood::checked(unsafe { raptor_backend_label(name.as_ptr(), name.len()) }) {
                1 => Some("Vulkan"),
                2 => Some("HIP"),
                3 => Some("CPU"),
                4 => Some("Hybrid (GPU use unverified)"),
                _ => None,
            };
            self.drive_version = status["drive_version"]
                .as_str()
                .filter(|v| raptor_blood::checked(unsafe { raptor_display_version(v.as_ptr(), v.len()) }))
                .map(str::to_owned);
        }
        #[cfg(not(feature = "blood"))]
        {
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
}

pub fn show(ctx: &egui::Context, state: &mut AboutState) {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if state.licenses_open {
            state.licenses_open = false;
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
    let mut licenses_open = state.licenses_open;
    egui::Window::new("Licenses")
        .open(&mut licenses_open)
        .collapsible(false)
        .show(ctx, |ui| {
            let notices = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|dir| dir.to_owned()))
                .and_then(|dir| {
                    std::fs::read_to_string(dir.join("THIRD-PARTY-LICENSES.txt"))
                        .or_else(|_| std::fs::read_to_string(dir.join("LICENSE")))
                        .ok()
                })
                .or_else(|| std::fs::read_to_string("/usr/share/doc/raptorllm/THIRD-PARTY-LICENSES.txt").ok())
                .or_else(|| std::fs::read_to_string("/usr/share/licenses/raptorllm/LICENSE").ok());
            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                let text = notices.as_deref().unwrap_or("License files were not found in this installation.");
                ui.add(egui::Label::new(text).selectable(true));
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
            ui.label("RaptorLLM runs models locally on this computer.");
            ui.horizontal(|ui| {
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
