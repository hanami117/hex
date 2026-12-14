//! Labs › Paste dictation audio strings: the Labs card title and summary.
//!
//! Not yet reviewed by native speakers, like their neighbouring tables.

/// Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.
#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("Paste dictation audio", ["Wklejaj dźwięk dyktowania", "粘贴听写音频", "音声入力の音声も貼り付ける", "Diktat-Audio einfügen", "Pegar audio del dictado", "Вставляти аудіо диктування"]),
    ("When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.", ["Gdy dyktujesz w aplikacji komputerowej OpenCode, Hex wkleja nagranie razem ze słowami. OpenCode używa dźwięku, gdy jego model potrafi słuchać, a w przeciwnym razie słów. Hex zapisuje dźwięk w historii tylko wtedy, gdy opcja „Zachowuj nagrania” jest włączona.", "当你向 OpenCode 桌面应用听写时，Hex 会将录音与文字一起粘贴。若当前模型支持音频输入，OpenCode 会使用录音，否则使用文字。仅在开启“保留录音”时，Hex 才会将音频保存到历史记录。", "OpenCode デスクトップアプリに音声入力すると、Hex はテキストと一緒に録音も貼り付けます。モデルが音声を聴ける場合は OpenCode が音声を使い、そうでなければテキストを使います。「録音を保存」がオンのときだけ、Hex は音声を履歴に保存します。", "Wenn du in die OpenCode-Desktop-App diktierst, fügt Hex die Aufnahme zusammen mit den Wörtern ein. OpenCode nutzt das Audio, wenn sein Modell zuhören kann, und sonst die Wörter. Hex speichert die Aufnahme nur im Verlauf, wenn „Aufnahmen behalten“ aktiviert ist.", "Cuando dictas en la app de escritorio de OpenCode, Hex pega la grabación junto con las palabras. OpenCode usa el audio cuando su modelo puede escuchar y las palabras en caso contrario. Hex solo guarda el audio en el historial si activas «Conservar grabaciones».", "Коли ви диктуєте в настільний застосунок OpenCode, Hex вставляє запис разом зі словами. OpenCode використовує аудіо, коли його модель може слухати, а інакше — слова. Hex зберігає аудіо в історії, лише якщо ввімкнено «Зберігати записи»."]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    ("Paste dictation audio", "Coller l’audio de la dictée"),
    (
        "When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.",
        "Lorsque vous dictez dans l’application de bureau OpenCode, Hex colle l’enregistrement avec les mots. OpenCode utilise l’audio si son modèle peut écouter, et les mots sinon. Hex enregistre l’audio dans l’historique uniquement si « Conserver les enregistrements » est activé.",
    ),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    ("Paste dictation audio", "Colar áudio do ditado"),
    (
        "When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.",
        "Quando você dita no app para computador do OpenCode, o Hex cola a gravação junto com as palavras. O OpenCode usa o áudio quando o modelo pode ouvir e as palavras caso contrário. O Hex só salva o áudio no histórico se a opção “Manter gravações” estiver ativada.",
    ),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    ("Paste dictation audio", "Вставлять аудио диктовки"),
    (
        "When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.",
        "Когда вы диктуете в настольное приложение OpenCode, Hex вставляет запись вместе со словами. OpenCode использует аудио, если его модель умеет слушать, и слова в противном случае. Hex сохраняет аудио в истории, только если включена функция «Сохранять записи».",
    ),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    ("Paste dictation audio", "Diktálás hangjának beillesztése"),
    (
        "When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.",
        "Amikor az OpenCode asztali alkalmazásba diktálsz, a Hex a szavakkal együtt a hangfelvételt is beilleszti. Az OpenCode a hangot használja, ha a modellje képes hallgatni, különben a szavakat. A Hex csak akkor menti a hangot az előzményekbe, ha a „Felvételek megőrzése” be van kapcsolva.",
    ),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    ("Paste dictation audio", "Dikte sesini yapıştır"),
    (
        "When you dictate into the OpenCode desktop app, Hex pastes the recording along with the words. OpenCode uses the audio when its model can listen, and the words otherwise. Hex saves the audio to History only if Keep recordings is on.",
        "OpenCode masaüstü uygulamasına dikte ettiğinizde Hex kaydı sözcüklerle birlikte yapıştırır. Modeli dinleyebiliyorsa OpenCode sesi, aksi halde sözcükleri kullanır. Hex yalnızca “Kayıtları sakla” açıkken sesi geçmişe kaydeder.",
    ),
];
