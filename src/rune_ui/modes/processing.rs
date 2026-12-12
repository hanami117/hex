use super::*;

pub(super) fn processing(
    ui: &Ui,
    p: Paint,
    selection: Selection,
    current: &DictationMode,
    layer: &mut Vec<El>,
) -> El {
    if super::super::platform_settings::opencode_managed() {
        let row = super::super::controls::managed_row(
            p,
            "processing-enabled",
            None,
            tr("OpenCode transformation"),
        );
        let mut rows = vec![row];
        rows.extend(neutral_voice::row(ui, p));
        rows.extend(prompt_rewrite::row(ui, p));
        return section(p, "processing", tr("Processing"), rows);
    }
    let enabled = current.post_processing.enabled;
    let codex = crate::labs::codex();
    let label = super::super::notes_writer::provider_text(tr("OpenCode transformation"));
    let can_toggle = enabled || codex || ui.models.available();
    let toggle = Switch::new(enabled)
        .disabled(!can_toggle)
        .on_toggle(|ui: &mut Ui| {
            let Some(current) = mode(&ui.settings, ui.modes.selected) else {
                return;
            };
            let enabled = !current.post_processing.enabled;
            update_mode(ui, |mode| mode.post_processing.enabled = enabled);
        })
        .build(p.k)
        .key("processing-toggle")
        .label(label.clone());
    let reason = (!can_toggle)
        .then(|| models::unavailable_reason(ui, OpenCodeFeature::Transformation))
        .flatten();
    let mut rows = vec![setting_row(p, "processing-enabled", &label, reason, toggle)];
    // Labs › Neutral voice and Rewrite as a prompt replace the rewrite for
    // this mode, so their rows sit beside the rewrite toggle, not inside it.
    rows.extend(neutral_voice::row(ui, p));
    rows.extend(prompt_rewrite::row(ui, p));
    if enabled {
        if !codex {
            rows.extend(models::rows(ui, p, Target::Mode(selection), layer));
        }
        rows.extend(short_rewrite::row(ui, p));
        rows.push(setting_row(
            p,
            "deadline",
            tr("Deadline"),
            Some(tr("Seconds")),
            TextInput::new(&ui.modes.editor.deadline)
                .label(tr("Deadline"))
                .placeholder("30")
                .width(Some(96.0))
                .on_edit(|ui: &mut Ui| &mut ui.modes.editor.deadline)
                .build(p.k)
                .key("deadline-field"),
        ));
        rows.push(
            col()
                .key("instructions")
                .px(METRICS.row_px)
                .py(8.0)
                .gap(6.0)
                .child(
                    text(tr("Instructions"))
                        .key("title")
                        .font(p.k.ty.ui)
                        .color(p.text()),
                )
                .child(
                    text(tr(
                        "System instructions for rewriting dictation in this mode",
                    ))
                    .key("description")
                    .font(DESCRIPTION)
                    .color(p.muted()),
                )
                .child(
                    TextArea::new(&ui.modes.editor.prompt)
                        .placeholder(super::super::notes_writer::provider_text(tr(
                            "Describe how OpenCode should rewrite your dictation…",
                        )))
                        .rows(4)
                        .width(None)
                        .on_edit(|ui: &mut Ui| &mut ui.modes.editor.prompt)
                        .build(p.k)
                        .key("prompt"),
                ),
        );
    }
    if !codex && let Some(notice) = models::unavailable(ui, p, OpenCodeFeature::Transformation) {
        rows.push(notice);
    }
    section(p, "processing", tr("Processing"), rows)
}
