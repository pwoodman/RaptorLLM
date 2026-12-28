use super::*;
use egui::{vec2, Frame, Margin, Stroke};

const PANEL: Color32 = Color32::from_rgb(18, 31, 43);
const EDGE: Color32 = Color32::from_rgb(48, 70, 84);

pub fn theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = INK;
    v.window_fill = PANEL;
    v.window_stroke = Stroke::new(1_f32, EDGE);
    v.extreme_bg_color = Color32::from_rgb(10, 21, 31);
    v.faint_bg_color = Color32::from_white_alpha(9);
    v.weak_text_color = Some(MUTED);
    v.hyperlink_color = MINT;
    v.selection.bg_fill = Color32::from_rgb(28, 65, 70);
    v.selection.stroke = Stroke::new(1_f32, MINT);
    for (state, fill) in [
        (&mut v.widgets.noninteractive, PANEL),
        (&mut v.widgets.inactive, Color32::from_rgb(27, 43, 55)),
        (&mut v.widgets.hovered, Color32::from_rgb(41, 63, 76)),
        (&mut v.widgets.active, Color32::from_rgb(39, 78, 81)),
        (&mut v.widgets.open, Color32::from_rgb(35, 57, 71)),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.corner_radius = 8.into();
        state.bg_stroke = Stroke::new(1_f32, EDGE);
        state.fg_stroke.color = Color32::from_rgb(239, 239, 251);
    }
    v.widgets.active.bg_stroke.color = MINT;
    v.widgets.hovered.bg_stroke.color = Color32::from_rgb(109, 157, 169);
    // eframe receives the Windows theme after creation. Keep text and panels
    // in the same palette even when the system preference changes.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(egui::viewport::SystemTheme::Dark));
    ctx.all_styles_mut(|style| {
        style.visuals = v.clone();
        style.spacing.item_spacing = vec2(9., 9.);
        style.spacing.button_padding = vec2(12., 7.);
        style.spacing.interact_size.y = 30.;
        for font in style.text_styles.values_mut() {
            font.size += 2.;
        }
    });
}

pub fn icon() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!(concat!(env!("OUT_DIR"), "/raptor.png"))).expect("packaged desktop icon")
}

fn raptor_texture(ui: &Ui) -> egui::TextureHandle {
    let id = egui::Id::new("raptor-mark");
    ui.ctx().data(|d| d.get_temp::<egui::TextureHandle>(id)).unwrap_or_else(|| {
        let image = icon();
        let pixels = egui::ColorImage::from_rgba_unmultiplied([image.width as usize, image.height as usize], &image.rgba);
        let t = ui.ctx().load_texture("raptor", pixels, Default::default());
        ui.ctx().data_mut(|d| d.insert_temp(id, t.clone()));
        t
    })
}

pub fn mark(ui: &mut Ui, width: f32) {
    let tex = raptor_texture(ui);
    let uv = egui::Rect::from_min_max(egui::pos2(0., 0.22), egui::pos2(1., 0.78));
    ui.add(egui::Image::new((tex.id(), vec2(width, width * uv.height()))).uv(uv));
}

pub fn primary(label: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(RichText::new(label.into()).strong().color(INK)).fill(MINT)
}

fn frosted_rail(ui: &Ui) {
    let rect = ui.max_rect().expand(14.);
    let glow = egui::Rect::from_min_max(rect.left_top(), egui::pos2(rect.right(), (rect.top() + 235.).min(rect.bottom())));
    let base = Color32::from_rgb(15, 27, 39);
    ui.painter().rect_filled(rect, 0., base);
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(glow.left_top(), Color32::from_rgb(32, 73, 83));
    mesh.colored_vertex(glow.right_top(), Color32::from_rgb(19, 44, 60));
    mesh.colored_vertex(glow.right_bottom(), base);
    mesh.colored_vertex(glow.left_bottom(), base);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    ui.painter().add(egui::Shape::mesh(mesh));
    ui.painter()
        .line_segment([rect.right_top(), rect.right_bottom()], Stroke::new(1_f32, EDGE));
}
pub fn card(ui: &mut Ui, body: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1_f32, EDGE))
        .inner_margin(16)
        .corner_radius(12)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            body(ui);
        });
}
const NAV: &[(Page, &str)] = &[
    (Page::Chat, "Chat"),
    (Page::Hub, "Model Hub"),
    (Page::Library, "My models"),
    (Page::Downloads, "Downloads"),
    (Page::Activity, "Performance"),
    (Page::Settings, "Settings"),
];

impl Desktop {
    fn settings(&mut self, ui: &mut Ui) {
        card(ui, |ui| {
            ui.heading("Runtime");
            ui.label("Unload an idle model after this many seconds. Set 0 to keep it loaded.");
            if let Some(idle) = self.idle.as_mut() {
                ui.add(egui::DragValue::new(idle).range(0..=86400).suffix(" s"));
            }
            ui.label("GPU for the next load");
            ui.selectable_value(&mut self.gpu, "auto".into(), "Automatic");
            for gpu in list(&self.status["gpu_devices"]) {
                ui.selectable_value(
                    &mut self.gpu,
                    gpu["index"].to_string(),
                    format!("{}   ·   {}", txt(&gpu["name"]), size(&gpu["vram_bytes"])),
                );
            }
            if ui.button("Apply settings").clicked() {
                let mut body = json!({"sleep_idle_seconds":self.idle});
                if self.gpu != self.status["selected_gpu"].as_str().unwrap_or("auto") {
                    body["gpu"] = json!(self.gpu);
                }
                self.post(Job::Update, "settings", body);
            }
        });
        card(ui, |ui| {
            ui.heading("Inference API");
            if self.share["running"] == true {
                ui.label(format!(
                    "Listening on {} port {}",
                    if self.share["lan"] == true {
                        "all IPv4 interfaces"
                    } else {
                        "loopback"
                    },
                    self.share["port"]
                ));
                if ui.button("Stop sharing").clicked() {
                    self.post(Job::Share, "sharing", json!({"action":"stop"}));
                }
            } else {
                ui.label("The desktop uses the local engine directly. Start a separate, key-protected API for other clients.");
                ui.horizontal(|ui| {
                    ui.label("Port");
                    ui.add(egui::DragValue::new(&mut self.port).range(1..=65535));
                });
                ui.checkbox(&mut self.lan, "Allow network connections over plain HTTP");
                if self.lan {
                    ui.colored_label(
                        Color32::YELLOW,
                        "Traffic and API keys are visible on the network. Use a trusted network only.",
                    );
                }
                ui.add(egui::TextEdit::singleline(&mut self.key).password(true).hint_text("Guest API key"));
                if ui.add_enabled(!self.key.is_empty(), egui::Button::new("Start API")).clicked() {
                    self.post(Job::Share,"sharing",json!({"action":"start","port":self.port,"lan":self.lan,"open":false,"keys":[{"label":"Desktop","secret":self.key}]}));
                    self.key.clear();
                }
            }
        });
    }
    fn activity(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Refresh history").clicked() {
                self.get(Job::Traces, "traces");
            }
            if ui.button("Load engine profile").clicked() {
                self.get(Job::Profile, "deep-dive");
            }
        });
        let s = &self.status;
        card(ui, |ui| {
            ui.label(format!(
                "{} requests    ·    {} input tokens    ·    {} generated",
                s["requests_total"], s["prompt_tokens_total"], s["tokens_generated_total"]
            ));
            ui.label(format!(
                "Available RAM   {}     ·     VRAM in use   {}",
                size(&s["host_memory"]["available_bytes"]),
                size(&s["gpu"]["vram_used_bytes"])
            ));
            if !s["active"].is_null() {
                ui.collapsing("Model placement and cache", |ui| {
                    ui.monospace(serde_json::to_string_pretty(&s["active"]).unwrap())
                });
            }
            if !self.profile.is_null() {
                ui.collapsing("Latest profile", |ui| {
                    ui.monospace(serde_json::to_string_pretty(&self.profile).unwrap())
                });
            }
        });
        let loading = self.busy(Job::Traces);
        self.traces.show(ui, loading);
    }
    fn navigation(&mut self, ui: &mut Ui) {
        frosted_rail(ui);
        ui.vertical_centered(|ui| {
            mark(ui, ui.available_width().min(184.));
            ui.label(RichText::new("RaptorLLM").strong().size(22.));
        });
        ui.add_space(12.);
        let active_downloads = list(&self.queue["downloads"])
            .iter()
            .filter(|j| matches!(txt(&j["state"]), "running" | "queued" | "verifying"))
            .count();
        let models = list(&self.status["models"]).iter().filter(|m| m["is_mmproj"] != true).count();
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 4.;
            for &(page, name) in NAV {
                let section = match page {
                    Page::Chat => "WORKSPACE",
                    Page::Hub => "MODELS",
                    Page::Activity => "ENGINE",
                    _ => "",
                };
                if !section.is_empty() {
                    ui.add_space(6.);
                    ui.label(RichText::new(section).small().color(MUTED));
                }
                let count = match page {
                    Page::Library => models,
                    Page::Downloads => active_downloads,
                    _ => 0,
                };
                let label = if count > 0 {
                    format!("{name}  ·  {count}")
                } else {
                    name.to_owned()
                };
                let mut button = egui::Button::selectable(self.page == page, label).corner_radius(8);
                if self.page == page {
                    button = button.stroke(Stroke::new(1_f32, Color32::from_rgb(72, 130, 139)));
                }
                if ui.add_sized([ui.available_width(), 36.], button).clicked() {
                    self.page = page;
                    if page == Page::Activity {
                        self.get(Job::Traces, "traces");
                    }
                    if page == Page::Library {
                        self.get(Job::Issues, "folders/library");
                    }
                }
            }
        });
        if self.page == Page::Chat {
            ui.add_space(8.);
            ui.separator();
            self.history(ui);
        }
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("engine-status")
            .frame(Frame::new().inner_margin(Margin::symmetric(12, 5)).fill(PANEL))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let device = list(&self.status["gpu_devices"]).iter().find(|gpu| gpu["selected"] == true);
                    let label = device.map(|gpu| txt(&gpu["name"])).unwrap_or("Engine settings");
                    if ui.small_button(label).on_hover_text("Open engine settings").clicked() {
                        self.page = Page::Settings;
                    }
                    if let Some(total) = self.status["gpu"]["vram_total_bytes"].as_f64().filter(|n| *n > 0.) {
                        ui.weak(format!(
                            "VRAM   {} / {:.2} GB",
                            size(&self.status["gpu"]["vram_used_bytes"]),
                            total / 1e9
                        ));
                    }
                    if let Some(speed) = self.status["telemetry"]["last_speed"].as_f64() {
                        ui.colored_label(MINT, format!("Last decode   {speed:.1} tok/s"));
                    }
                    let progress = &self.status["model_progress"];
                    if !progress.is_null() {
                        ui.spinner();
                        let stage = match txt(&progress["stage"]) {
                            "clearing_cache" => "Clearing cache",
                            "releasing_memory" => "Releasing memory",
                            _ if progress["operation"] == "unloading" => "Unloading",
                            _ => "Loading",
                        };
                        if let Some(n) = progress["layers_total"].as_u64().filter(|n| *n > 0) {
                            ui.label(format!("{stage}  ·  {} / {n} layers", progress["layers_done"]));
                        } else {
                            ui.label(stage);
                        }
                    }
                });
            });
    }
}
impl eframe::App for Desktop {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.events();
        self.status_bar(ctx);
        if self.sidebar {
            egui::SidePanel::left("nav")
                .exact_width(218.)
                .resizable(false)
                .frame(Frame::new().inner_margin(14))
                .show(ctx, |ui| self.navigation(ui));
        }
        egui::CentralPanel::default()
            .frame(Frame::new().fill(INK).inner_margin(Margin::same(20)))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(if self.sidebar { "Hide menu" } else { "Show menu" }).clicked() {
                        self.sidebar = !self.sidebar;
                    }
                    ui.heading(NAV.iter().find(|(p, _)| *p == self.page).unwrap().1);
                    let active = &self.status["active"];
                    if !active.is_null() {
                        let name = format!("{}  ·  {}", txt(&active["backend"]), txt(&active["id"]));
                        if ui
                            .add(egui::Button::new(RichText::new(&name).color(MINT)).truncate())
                            .on_hover_text(format!("Manage loaded model · {name}"))
                            .clicked()
                        {
                            self.page = Page::Library;
                            self.get(Job::Issues, "folders/library");
                        }
                    } else if self.status.is_null() {
                        ui.weak("Starting local engine");
                    } else {
                        ui.weak("No model loaded");
                    }
                    if self.jobs.iter().any(|(j, _)| !matches!(j, Job::Queue | Job::Status | Job::Chat)) {
                        ui.spinner();
                    }
                });
                ui.separator();
                if !self.error.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Dismiss").clicked() {
                            self.error.clear();
                        }
                        ui.colored_label(Color32::LIGHT_RED, &self.error);
                    });
                } else if !self.notice.is_empty() {
                    ui.colored_label(MINT, &self.notice);
                }
                if self.page == Page::Chat {
                    self.conversation(ui);
                } else {
                    let ready = ![
                        Job::Chat,
                        Job::Save,
                        Job::Drive,
                        Job::DriveCheck,
                        Job::Search,
                        Job::Update,
                        Job::Share,
                    ]
                    .into_iter()
                    .any(|j| self.busy(j));
                    egui::ScrollArea::vertical().id_salt(self.page as usize).show(ui, |ui| {
                        ui.add_enabled_ui(ready || self.page == Page::Activity, |ui| match self.page {
                            Page::Library => self.models(ui),
                            Page::Hub => self.hub(ui),
                            Page::Downloads => self.downloads(ui),
                            Page::Settings => self.settings(ui),
                            Page::Activity => self.activity(ui),
                            Page::Chat => {}
                        });
                    });
                }
            });
        self.smoke();
    }
}
