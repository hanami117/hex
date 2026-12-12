//! Labs › Sound-alike vocabulary strings: the Labs card title and summary.
//!
//! Not yet reviewed by native speakers, like their neighbouring tables.

/// Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.
#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("Fast Cohere dictation", ["Szybkie dyktowanie Cohere","快速 Cohere 听写","Cohere 高速音声入力","Schnelles Diktieren mit Cohere","Dictado rápido con Cohere","Швидке диктування Cohere"]),
    ("Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano", ["Rozpoznawaj przy krótszych pauzach i używaj słownika w Cohere 2 i Nano","Cohere 2 和 Nano 在较短停顿时转写并使用你的词汇表","Cohere 2 と Nano で短い間にも認識し、単語リストを使用","Mit Cohere 2 und Nano kürzere Pausen nutzen und Wortschatz anwenden","Transcribir en pausas más cortas y usar tu vocabulario con Cohere 2 y Nano","Розпізнавати під час коротших пауз і використовувати словник із Cohere 2 та Nano"]),
    ("Codex", ["Codex","Codex","Codex","Codex","Codex","Codex"]),
    ("Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries", ["Użyj Codex GPT-6 Luna (low) do włączonych poprawek AI i zewnętrznych podsumowań spotkań","使用 Codex GPT-6 Luna (low) 进行已启用的 AI 改写和外部会议摘要","有効な AI 書き換えと外部の会議要約に Codex GPT-6 Luna (low) を使用","Codex GPT-6 Luna (low) für aktivierte KI-Umschreibungen und externe Besprechungszusammenfassungen nutzen","Usar Codex GPT-6 Luna (low) para reescrituras de IA activadas y resúmenes externos de reuniones","Використовувати Codex GPT-6 Luna (low) для ввімкненого ШІ-редагування й зовнішніх підсумків зустрічей"]),
    ("Muted calls", ["Wyciszone rozmowy","静音通话","ミュート中の通話","Stummgeschaltete Anrufe","Llamadas silenciadas","Виклики без мікрофона"]),
    ("Detect supported meetings from playback even when your microphone is off", ["Wykrywaj obsługiwane spotkania po dźwięku nawet przy wyłączonym mikrofonie","即使麦克风关闭也可从播放声音检测支持的会议","マイクがオフでも再生音から対応する会議を検出","Unterstützte Besprechungen auch bei ausgeschaltetem Mikrofon an der Wiedergabe erkennen","Detectar reuniones compatibles por el audio incluso con el micrófono apagado","Виявляти підтримувані зустрічі за звуком навіть із вимкненим мікрофоном"]),
    ("Media notes", ["Notatki z multimediów","媒体笔记","メディアのメモ","Mediennotizen","Notas multimedia","Медіанотатки"]),
    ("Offer to record playing videos and podcasts for notes without your microphone", ["Proponuj nagrywanie filmów i podcastów na potrzeby notatek bez mikrofonu","提示录制正在播放的视频和播客以做笔记，不使用麦克风","マイクを使わずに動画やポッドキャストの音声をメモ用に録音することを提案","Aufnahme laufender Videos und Podcasts für Notizen ohne Mikrofon anbieten","Ofrecer grabar vídeos y pódcasts para tomar notas sin micrófono","Пропонувати запис відео й подкастів для нотаток без мікрофона"]),
    ("Long dictation", ["Długie dyktowanie","长时间听写","長時間の音声入力","Langes Diktat","Dictado largo","Тривале диктування"]),
    ("Record microphone-only sessions for hours in Meetings", ["Nagrywaj godzinami tylko mikrofon w Spotkaniach","在会议中仅使用麦克风录制数小时","会議でマイクのみを数時間録音","In Besprechungen stundenlang nur das Mikrofon aufnehmen","Grabar solo el micrófono durante horas en Reuniones","Записувати лише мікрофон годинами в розділі зустрічей"]),
    ("Sound-alike vocabulary", ["Słownictwo po brzmieniu", "按读音匹配词汇表", "音の似た語彙", "Ähnlich klingendes Vokabular", "Vocabulario por sonido", "Словник за звучанням"]),
    ("Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same", ["Pisz imiona i rozdzielone słowa ze słownictwa po swojemu, gdy transkrypcja zapisze je inaczej, ale tak samo brzmiące", "当转写把词汇表中的名字或被拆开的词写成读音相同的其他形式时，按你的写法拼写", "書き起こしが語彙の名前や分かれた語を同じ音の別の表記で書いたとき、あなたの表記に直します", "Schreibe Namen und getrennte Wörter aus deinem Vokabular auf deine Art, wenn ein Transkript sie anders, aber gleich klingend schreibt", "Escribe a tu manera los nombres y palabras separadas de tu vocabulario cuando una transcripción los escriba de otra forma que suena igual", "Пишіть імена й розділені слова зі словника по-своєму, коли транскрипт записує їх інакше, але так само на слух"]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    ("Fast Cohere dictation", "Dictée rapide avec Cohere"),
    (
        "Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano",
        "Transcrire aux pauses plus courtes et utiliser votre vocabulaire avec Cohere 2 et Nano",
    ),
    ("Codex", "Codex"),
    (
        "Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries",
        "Utiliser Codex GPT-6 Luna (low) pour les réécritures IA activées et les résumés de réunion externes",
    ),
    ("Muted calls", "Appels en sourdine"),
    (
        "Detect supported meetings from playback even when your microphone is off",
        "Détecter les réunions compatibles grâce au son même quand le micro est coupé",
    ),
    ("Media notes", "Notes multimédias"),
    (
        "Offer to record playing videos and podcasts for notes without your microphone",
        "Proposer d’enregistrer les vidéos et podcasts pour prendre des notes sans micro",
    ),
    ("Long dictation", "Dictée longue"),
    (
        "Record microphone-only sessions for hours in Meetings",
        "Enregistrer uniquement le micro pendant des heures dans Réunions",
    ),
    ("Sound-alike vocabulary", "Vocabulaire par le son"),
    (
        "Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same",
        "Écrire à votre façon les noms et mots coupés de votre vocabulaire quand une transcription les écrit autrement, avec le même son",
    ),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    ("Fast Cohere dictation", "Ditado rápido com Cohere"),
    (
        "Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano",
        "Transcrever em pausas mais curtas e usar o vocabulário com Cohere 2 e Nano",
    ),
    ("Codex", "Codex"),
    (
        "Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries",
        "Usar Codex GPT-6 Luna (low) para reescritas de IA ativadas e resumos externos de reuniões",
    ),
    ("Muted calls", "Chamadas silenciadas"),
    (
        "Detect supported meetings from playback even when your microphone is off",
        "Detectar reuniões compatíveis pelo áudio mesmo com o microfone desligado",
    ),
    ("Media notes", "Notas de mídia"),
    (
        "Offer to record playing videos and podcasts for notes without your microphone",
        "Oferecer gravação de vídeos e podcasts para notas sem microfone",
    ),
    ("Long dictation", "Ditado longo"),
    (
        "Record microphone-only sessions for hours in Meetings",
        "Gravar apenas o microfone por horas em Reuniões",
    ),
    ("Sound-alike vocabulary", "Vocabulário pelo som"),
    (
        "Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same",
        "Escreva do seu jeito os nomes e palavras separadas do seu vocabulário quando uma transcrição os escrever de outra forma com o mesmo som",
    ),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    ("Fast Cohere dictation", "Быстрая диктовка Cohere"),
    (
        "Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano",
        "Распознавать в коротких паузах и применять словарь в Cohere 2 и Nano",
    ),
    ("Codex", "Codex"),
    (
        "Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries",
        "Использовать Codex GPT-6 Luna (low) для включённого ИИ-редактирования и внешних сводок встреч",
    ),
    ("Muted calls", "Звонки без микрофона"),
    (
        "Detect supported meetings from playback even when your microphone is off",
        "Определять поддерживаемые встречи по звуку даже с выключенным микрофоном",
    ),
    ("Media notes", "Медиазаметки"),
    (
        "Offer to record playing videos and podcasts for notes without your microphone",
        "Предлагать запись видео и подкастов для заметок без микрофона",
    ),
    ("Long dictation", "Длительная диктовка"),
    (
        "Record microphone-only sessions for hours in Meetings",
        "Записывать только микрофон часами в разделе встреч",
    ),
    ("Sound-alike vocabulary", "Словарь по звучанию"),
    (
        "Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same",
        "Пишите имена и разделённые слова из словаря по-своему, когда транскрипт записывает их иначе, но так же на слух",
    ),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    ("Fast Cohere dictation", "Gyors Cohere diktálás"),
    (
        "Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano",
        "Átírás rövidebb szünetekben saját szótárral a Cohere 2 és Nano használatakor",
    ),
    ("Codex", "Codex"),
    (
        "Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries",
        "Codex GPT-6 Luna (low) használata az engedélyezett MI-átfogalmazáshoz és külső értekezlet-összegzéshez",
    ),
    ("Muted calls", "Némított hívások"),
    (
        "Detect supported meetings from playback even when your microphone is off",
        "Támogatott értekezletek észlelése lejátszásból kikapcsolt mikrofonnál is",
    ),
    ("Media notes", "Médiajegyzetek"),
    (
        "Offer to record playing videos and podcasts for notes without your microphone",
        "Lejátszott videók és podcastok felvételének felajánlása jegyzeteléshez mikrofon nélkül",
    ),
    ("Long dictation", "Hosszú diktálás"),
    (
        "Record microphone-only sessions for hours in Meetings",
        "Többórás felvétel csak mikrofonnal az Értekezletekben",
    ),
    ("Sound-alike vocabulary", "Hangzás szerinti szókincs"),
    (
        "Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same",
        "A szókincsed neveit és szétválasztott szavait a te írásmódoddal írja, ha az átirat másképp, de ugyanúgy hangzóan írja őket",
    ),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    ("Fast Cohere dictation", "Hızlı Cohere diktesi"),
    (
        "Decode at shorter pauses and apply your vocabulary with Cohere 2 and Nano",
        "Cohere 2 ve Nano ile kısa duraklamalarda yazıya dök ve sözlüğünü uygula",
    ),
    ("Codex", "Codex"),
    (
        "Use Codex GPT-6 Luna (low) for enabled AI rewrites and external meeting summaries",
        "Etkin yapay zeka düzenlemeleri ve harici toplantı özetleri için Codex GPT-6 Luna (low) kullan",
    ),
    ("Muted calls", "Sessize alınmış aramalar"),
    (
        "Detect supported meetings from playback even when your microphone is off",
        "Mikrofon kapalıyken bile desteklenen toplantıları çalınan sesten algıla",
    ),
    ("Media notes", "Medya notları"),
    (
        "Offer to record playing videos and podcasts for notes without your microphone",
        "Oynatılan videoları ve podcast’leri not almak için mikrofonsuz kaydetmeyi öner",
    ),
    ("Long dictation", "Uzun dikte"),
    (
        "Record microphone-only sessions for hours in Meetings",
        "Toplantılar’da saatlerce yalnızca mikrofonu kaydet",
    ),
    ("Sound-alike vocabulary", "Sese göre sözlük"),
    (
        "Spell names and split words from your Vocabulary your way when a transcript writes them another way that sounds the same",
        "Bir döküm sözlüğündeki adları ve ayrılmış kelimeleri aynı sesle ama başka biçimde yazdığında onları senin yazdığın gibi yaz",
    ),
];
