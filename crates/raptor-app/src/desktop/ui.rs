use super::*;
use egui::{vec2, Frame, Margin, Stroke};

pub(super) const PANEL: Color32 = Color32::from_rgb(18, 31, 43);
pub(super) const EDGE: Color32 = Color32::from_rgb(48, 70, 84);

pub fn contrast(ctx: &egui::Context, high: bool) {
    ctx.all_styles_mut(|style| {
        style.visuals.weak_text_color = Some(if high { Color32::WHITE } else { MUTED });
        let edge = if high { Color32::WHITE } else { EDGE };
        style.visuals.widgets.inactive.bg_stroke.color = edge;
        style.visuals.widgets.noninteractive.bg_stroke.color = edge;
    });
}

pub fn theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    let [extreme, selection, inactive, hovered, active, open, foreground, edge] = interface::layout()
        .colors
        .map(|rgb| Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8));
    v.panel_fill = INK;
    v.window_fill = PANEL;
    v.window_stroke = Stroke::new(1_f32, EDGE);
    v.extreme_bg_color = extreme;
    v.faint_bg_color = Color32::from_white_alpha(9);
    v.weak_text_color = Some(MUTED);
    v.hyperlink_color = MINT;
    v.selection.bg_fill = selection;
    v.selection.stroke = Stroke::new(1_f32, MINT);
    for (state, fill) in [
        (&mut v.widgets.noninteractive, PANEL),
        (&mut v.widgets.inactive, inactive),
        (&mut v.widgets.hovered, hovered),
        (&mut v.widgets.active, active),
        (&mut v.widgets.open, open),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.corner_radius = 8.into();
        state.bg_stroke = Stroke::new(1_f32, EDGE);
        state.fg_stroke.color = foreground;
    }
    v.widgets.active.bg_stroke.color = MINT;
    v.widgets.hovered.bg_stroke.color = edge;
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
    ui.add(egui::Image::new((tex.id(), vec2(width, width))));
}

pub fn primary(label: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(RichText::new(label.into()).strong().color(INK)).fill(MINT)
}

fn sidebar_toggle(ui: &mut Ui, expanded: bool) -> egui::Response {
    let label = if expanded { "Hide sidebar" } else { "Show sidebar" };
    let response = ui.add(egui::Button::new("").min_size(vec2(34., 32.)).frame(false));
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, label));
    let stroke = Stroke::new(1.5_f32, if response.hovered() || response.has_focus() { MINT } else { MUTED });
    let rect = egui::Rect::from_center_size(response.rect.center(), vec2(19., 16.));
    ui.painter().rect_stroke(rect, 3, stroke, egui::StrokeKind::Middle);
    ui.painter().vline(rect.left() + 6., rect.y_range(), stroke);
    response.on_hover_text(label)
}

fn frosted_rail(ui: &Ui) {
    let rect = ui.max_rect().expand(14.);
    let glow = egui::Rect::from_min_max(rect.left_top(), egui::pos2(rect.right(), (rect.top() + 160.).min(rect.bottom())));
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
fn nav_button(ui: &mut Ui, page: Page, name: &str, count: usize, selected: bool) -> egui::Response {
    let id = ui.make_persistent_id(name);
    let icon = egui::Atom::custom(id, vec2(20., 20.));
    let mut button = egui::Button::selectable(selected, (icon, name))
        .min_size(vec2(ui.available_width(), 33.))
        .right_text(if count > 0 { count.to_string() } else { String::new() });
    if selected {
        button = button.stroke(Stroke::new(1_f32, Color32::from_rgb(72, 130, 139)));
    }
    let response = button.atom_ui(ui);
    if let Some(rect) = response.rect(id) {
        let stroke = Stroke::new(1.6_f32, if selected || response.response.hovered() { MINT } else { MUTED });
        let p = ui.painter();
        let at = |x, y| rect.center() + vec2(x, y);
        #[cfg(feature = "blood")]
        for path in &super::interface::layout().icons[page as usize] {
            if let [x, y, r] = path[..] {
                if r < 0 {
                    p.circle_filled(at(x as f32, y as f32), -(r as f32), stroke.color);
                } else {
                    p.circle_stroke(at(x as f32, y as f32), r as f32, stroke);
                }
            } else {
                let points = path.chunks_exact(2).map(|xy| at(xy[0] as f32, xy[1] as f32)).collect();
                p.add(egui::Shape::line(points, stroke));
            }
        }
        #[cfg(not(feature = "blood"))]
        let line = |points: &[(f32, f32)]| {
            p.add(egui::Shape::line(points.iter().map(|&(x, y)| at(x, y)).collect(), stroke));
        };
        #[cfg(not(feature = "blood"))]
        match page {
            Page::Chat => line(&[
                (-7., -6.),
                (7., -6.),
                (7., 4.),
                (-1., 4.),
                (-6., 8.),
                (-6., 4.),
                (-7., 4.),
                (-7., -6.),
            ]),
            Page::Hub => {
                p.circle_stroke(rect.center(), 8., stroke);
                line(&[(-4., 4.), (-1., -1.), (4., -4.), (1., 1.), (-4., 4.)]);
            }
            Page::Library => {
                for y in [-4., 0., 4.] {
                    line(&[(-8., y), (0., y + 4.), (8., y)]);
                }
                line(&[(-8., -4.), (0., -8.), (8., -4.)]);
            }
            Page::Downloads => {
                line(&[(0., -8.), (0., 3.)]);
                line(&[(-5., -2.), (0., 3.), (5., -2.)]);
                line(&[(-7., 3.), (-7., 7.), (7., 7.), (7., 3.)]);
            }
            Page::Activity => line(&[(-9., 0.), (-5., 0.), (-2., -7.), (2., 7.), (5., 0.), (9., 0.)]),
            Page::Workflows => line(&[(-8., -5.), (-2., -5.), (-2., 5.), (6., 5.), (3., 2.), (6., 5.), (3., 8.)]),
            Page::Settings => {
                for (x, y) in [(-3., -5.), (3., 0.), (-3., 5.)] {
                    line(&[(-8., y), (8., y)]);
                    p.circle_filled(at(x, y), 2., stroke.color);
                }
            }
        }
    }
    response.response
}

fn write_chat_export(path: &std::path::Path, content: &str) -> anyhow::Result<()> {
    use std::io::Write;
    let directory = path.parent().ok_or_else(|| anyhow::anyhow!("Choose a destination folder."))?;
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(content.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist_noclobber(path)?;
    Ok(())
}

impl Desktop {
    fn export_chat(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&super::interface::layout().dialogs[0])
            .add_filter("Markdown", &["md"])
            .save_file()
        else {
            return;
        };
        let result = write_chat_export(&path, &self.chat.export_markdown());
        match result {
            Ok(()) => self.notice = "Conversation exported to a new local file.".into(),
            Err(error) => self.error = format!("Could not export conversation; existing files were not replaced: {error:#}"),
        }
    }

    fn show_command_palette(&mut self, ctx: &egui::Context) {
        if !self.command_palette {
            return;
        }
        let mut open = true;
        let mut close = false;
        egui::Window::new("Commands and shortcuts")
            .open(&mut open)
            .collapsible(false)
            .show(ctx, |ui| {
                let idle = self.access(self.page, 0, 0).commands;
                if ui
                    .add_enabled(idle, egui::Button::new("New chat"))
                    .on_disabled_hover_text(self.action_blocked_reason())
                    .clicked()
                {
                    self.new_chat();
                    close = true;
                }
                for (page, label) in interface::pages(&interface::layout().palette) {
                    if ui.button(label).clicked() {
                        self.page = page;
                        close = true;
                    }
                }
                ui.separator();
                ui.strong("Select a model");
                let mut selected_model = None;
                egui::ScrollArea::vertical()
                    .id_salt("command-models")
                    .max_height(120.)
                    .show(ui, |ui| {
                        for model in list(&self.status["models"]) {
                            let id = txt(&model["id"]);
                            if id.is_empty() || model["is_mmproj"] == true || !list(&model["modalities"]).iter().any(|mode| mode == "text")
                            {
                                continue;
                            }
                            if ui
                                .add_enabled(idle, egui::Button::new(id))
                                .on_disabled_hover_text(self.action_blocked_reason())
                                .clicked()
                            {
                                selected_model = Some(id.to_owned());
                            }
                        }
                    });
                if let Some(model) = selected_model {
                    self.choose_model(model, Intent::Select);
                    close = true;
                }
                if ui
                    .add_enabled(idle && self.chat.can_export(), egui::Button::new("Export chat as Markdown"))
                    .on_disabled_hover_text(if !self.chat.can_export() {
                        "There are no messages to export."
                    } else {
                        self.action_blocked_reason()
                    })
                    .clicked()
                {
                    self.export_chat();
                    close = true;
                }
                let model_reason = if self.selected.is_empty() {
                    "Select a model first."
                } else {
                    self.action_blocked_reason()
                };
                if ui
                    .add_enabled(idle && !self.selected.is_empty(), egui::Button::new("Unload selected model"))
                    .on_disabled_hover_text(model_reason)
                    .clicked()
                {
                    let path = format!("models/{}/sleep", escape(&self.selected));
                    self.post(Job::Update, &path, json!({}));
                    close = true;
                }
                if ui
                    .add_enabled(idle && !self.selected.is_empty(), egui::Button::new("Toggle thinking"))
                    .on_disabled_hover_text(model_reason)
                    .clicked()
                {
                    let settings = self.chat.generation(&self.selected);
                    settings.thinking = Some(settings.thinking != Some(true));
                    close = true;
                }
                ui.separator();
                ui.label("Ctrl+N new chat · Ctrl+K search · Ctrl+Enter send or queue");
                ui.label("Ctrl+Shift+E edit · R retry · G regenerate · C continue · D delete · B branch");
                ui.weak("Message actions ask whether to change this chat or create a branch.");
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) || !open || close {
            self.command_palette = false;
        }
    }

    fn settings(&mut self, ui: &mut Ui) {
        card(ui, |ui| {
            ui.heading("Appearance");
            let mut zoom = ui.ctx().zoom_factor();
            if ui.add(egui::Slider::new(&mut zoom, 0.7..=2.0).text("UI zoom")).changed() {
                ui.ctx().set_zoom_factor(zoom);
            }
            if ui.checkbox(&mut self.preferences.high_contrast, "High contrast theme").changed() {
                contrast(ui.ctx(), self.preferences.high_contrast);
            }
            if ui.button("About RaptorLLM").clicked() {
                self.about.about_open = true;
            }
        });
        card(ui, |ui| {
            ui.heading("Runtime");
            ui.strong("Auto-unload idle models");
            ui.weak("Each model has its own timer. It starts after the last reply finishes.");
            if let Some(idle) = self.idle.as_mut() {
                ui.horizontal_wrapped(|ui| {
                    let view = interface::layout();
                    for (label, seconds) in view.timers.iter().zip(view.idle) {
                        ui.selectable_value(idle, seconds, label.as_str());
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Custom");
                    let mut minutes = *idle / 60;
                    let mut seconds = *idle % 60;
                    ui.add(egui::DragValue::new(&mut minutes).range(0..=1440).suffix(" min"));
                    ui.add(egui::DragValue::new(&mut seconds).range(0..=59).suffix(" s"));
                    *idle = (minutes * 60 + seconds).min(86400);
                });
            }
            ui.add_space(8.);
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
        card(ui, |ui| self.sharing.show(ui, &self.state));
    }
    fn activity(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Refresh history").clicked() {
                let path = self.traces.next_request();
                self.get(Job::Traces, &path);
            }
            if ui.button("Load engine profile").clicked() {
                self.get(Job::Profile, "deep-dive");
            }
        });
        let s = &self.status;
        card(ui, |ui| {
            ui.label(format!(
                "{} server attempts (including errors)    ·    {} input tokens    ·    {} generated",
                runs::scalar_text(&s["requests_total"]),
                runs::scalar_text(&s["prompt_tokens_total"]),
                runs::scalar_text(&s["tokens_generated_total"])
            ));
            ui.weak("Process counters cover instrumented server routes, not all CLI or bridge activity.");
            ui.label(format!(
                "Available RAM   {}     ·     VRAM in use   {}",
                size(&s["host_memory"]["available_bytes"]),
                size(&s["gpu"]["vram_used_bytes"])
            ));
            runs::utilization(ui, s, &self.profile);
            self.traces.charts(ui);
        });
        self.traces.export_controls(ui, &self.status, &self.profile);
        self.benchmark_ui(ui);
        let loading = self.busy(Job::Traces);
        self.traces.show(ui, loading);
    }
    fn navigation(&mut self, ui: &mut Ui) {
        frosted_rail(ui);
        ui.horizontal(|ui| {
            mark(ui, 43.);
            ui.label(RichText::new("RaptorLLM").strong().size(21.));
        });
        ui.add_space(5.);
        if ui
            .add_enabled(
                self.can_switch_chat() && !self.workflows.is_active() && self.workflow_dispatch.is_none(),
                primary("+  New chat")
                    .min_size(vec2(ui.available_width(), 36.))
                    .right_text(RichText::new("Ctrl+N").small().color(INK)),
            )
            .on_disabled_hover_text(self.action_blocked_reason())
            .clicked()
        {
            self.new_chat();
        }
        let active_downloads = list(&self.queue["downloads"])
            .iter()
            .filter(|j| matches!(txt(&j["state"]), "running" | "queued" | "verifying"))
            .count();
        let models = list(&self.status["models"]).iter().filter(|m| m["is_mmproj"] != true).count();
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 4.;
            for (page, name) in interface::pages(&interface::layout().nav) {
                let count = self.access(page, models, active_downloads).badge;
                if nav_button(ui, page, name, count, self.page == page).clicked() {
                    self.page = page;
                    if page == Page::Activity {
                        let path = self.traces.next_request();
                        self.get(Job::Traces, &path);
                    }
                    if page == Page::Library {
                        self.get(Job::Issues, "folders/library");
                    }
                }
            }
        });
        ui.separator();
        ui.add_enabled_ui(self.access(self.page, 0, 0).history, |ui| self.history(ui));
    }

    fn status_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("engine-status")
            .frame(Frame::new().inner_margin(Margin::symmetric(12, 5)).fill(PANEL))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format!("v{}", raptor_engine::release_version()));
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
                    if self.status["gpu"]["core_available"] == true {
                        if let Some(busy) = self.status["gpu"]["gpu_busy_percent"].as_u64() {
                            ui.weak(format!("GPU {busy}%"));
                        }
                    }
                    if let Some(busy) = self.status["gpu"]["memory_busy_percent"].as_u64() {
                        ui.weak(format!("Memory {busy}%"));
                    }
                    for (key, unit) in [("temp_celsius", "°C"), ("power_watts", "W")] {
                        if let Some(value) = self.status["gpu"][key].as_f64().filter(|n| n.is_finite() && *n > 0.) {
                            ui.weak(format!("{value:.0} {unit}"));
                        }
                    }
                    if let Some(total) = self.status["gpu"]["gtt_total_bytes"].as_f64().filter(|n| *n > 0.) {
                        ui.weak(format!(
                            "GTT {} / {:.2} GB",
                            size(&self.status["gpu"]["gtt_used_bytes"]),
                            total / 1e9
                        ));
                    }
                    if let (Some(used), Some(cap)) = (
                        self.status["active"]["pager_used_pages"].as_u64(),
                        self.status["active"]["kv_pages"].as_u64(),
                    ) {
                        ui.weak(format!("Pager {used}/{cap}"))
                            .on_hover_text("Engine pager only; excludes executor-owned KV and may be the last idle snapshot.");
                    }
                    if let Some(queue) = self.status["batch_queue_len"].as_u64() {
                        ui.weak(format!("Queue {queue}")).on_hover_text("Native batch queue only");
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
        let mut after = 0;
        loop {
            let command = self.frame_next(after);
            if command == 0 {
                break;
            }
            assert!(command > after && command <= 16, "invalid desktop transition");
            after = command;
            match command {
                1 => self.events(),
                2 => self.pump_workflows(),
                3 => self.advance_prompt_queue(),
                4 => {
                    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::P)) {
                        self.command_palette = !self.command_palette;
                    }
                    self.chat_shortcuts(ctx);
                }
                5 => {
                    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::N)) {
                        self.new_chat();
                    }
                }
                6 => {
                    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::K)) {
                        egui::Popup::close_all(ctx);
                        self.sidebar = true;
                        self.chat.focus_search = true;
                    }
                }
                7 => self.status_bar(ctx),
                8 => {
                    egui::SidePanel::left("nav")
                        .exact_width(interface::layout().window[4] as f32)
                        .resizable(false)
                        .frame(Frame::new().inner_margin(interface::layout().window[5] as i8))
                        .show(ctx, |ui| self.navigation(ui));
                }
                9 => self.workspace_view(ctx),
                10 => self.switch_dialog(ctx),
                11 => self.show_command_palette(ctx),
                12 => {
                    if about::show_welcome(ctx, &mut self.about) {
                        self.welcome_open = false;
                        self.preferences.welcome_seen = true;
                        self.save_preferences();
                        self.start_setup();
                    }
                }
                13 => {
                    self.about.update_status(&self.status);
                    about::show(ctx, &mut self.about);
                    self.setup_dialog(ctx);
                }
                14 => self.open_verified_download_if_requested(),
                15 => {
                    self.update_preferences();
                    self.update_drafts();
                    self.smoke();
                }
                16 => {
                    let now = Instant::now();
                    self.toasts.observe(&self.error, &self.drafts_error, &self.notice, now);
                    self.toasts.show(ctx, now);
                }
                _ => unreachable!(),
            }
        }
    }
}

impl Desktop {
    fn workspace_view(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(INK)
                    .inner_margin(Margin::same(interface::layout().window[6] as i8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if sidebar_toggle(ui, self.sidebar).clicked() {
                        self.sidebar = !self.sidebar;
                    }
                    let title = if self.page == Page::Chat {
                        self.chat.title()
                    } else {
                        interface::layout().labels[self.page as usize].as_str()
                    };
                    let active = &self.status["active"];
                    let loaded: Vec<_> = list(&self.status["models"])
                        .iter()
                        .filter(|m| loaded(m))
                        .map(|m| txt(&m["id"]))
                        .collect();
                    let reserve = if loaded.is_empty() { 44. } else { 230. };
                    ui.allocate_ui(vec2(ui.available_width() - reserve, 32.), |ui| {
                        ui.add(egui::Label::new(RichText::new(title).strong().size(21.)).truncate())
                            .on_hover_text(title);
                    });
                    if self.jobs.iter().any(|(j, _)| !matches!(j, Job::Queue | Job::Status | Job::Chat)) {
                        ui.spinner();
                    }
                    if !loaded.is_empty() {
                        let name = if loaded.len() > 1 {
                            format!("{} models loaded", loaded.len())
                        } else if active.is_null() {
                            format!("Loaded  ·  {}", loaded[0])
                        } else {
                            format!("{}  ·  {}", txt(&active["backend"]), txt(&active["id"]))
                        };
                        if ui
                            .add(egui::Button::new(RichText::new(&name).color(MINT)).truncate())
                            .on_hover_text(format!("Manage loaded models\n{}", loaded.join("\n")))
                            .clicked()
                        {
                            self.page = Page::Library;
                            self.get(Job::Issues, "folders/library");
                        }
                    }
                });
                ui.separator();
                if !self.drafts_error.is_empty() {
                    ui.colored_label(Color32::LIGHT_RED, &self.drafts_error);
                }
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
                if self.save_failed && !self.busy(Job::Save) && !self.busy(Job::Chat) {
                    ui.colored_label(
                        Color32::LIGHT_YELLOW,
                        "The unsaved conversation is only in memory. Retry before closing.",
                    );
                    if ui.button("Retry saving conversation").clicked() {
                        self.save_chat();
                    }
                }
                if self.page == Page::Chat {
                    self.conversation(ui);
                } else {
                    let ready = self.access(self.page, 0, 0).ready;
                    egui::ScrollArea::vertical().id_salt(self.page as usize).show(ui, |ui| {
                        ui.add_enabled_ui(ready, |ui| match self.page {
                            Page::Library => self.models(ui),
                            Page::Hub => self.hub(ui),
                            Page::Downloads => self.downloads(ui),
                            Page::Settings => self.settings(ui),
                            Page::Activity => self.activity(ui),
                            Page::Workflows => self.workflows.ui(ui),
                            Page::Chat => {}
                        });
                    });
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_export_never_replaces_an_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat.md");
        write_chat_export(&path, "first").unwrap();
        assert!(write_chat_export(&path, "second").is_err());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "first");
    }
}
