// arch/parakeet/vocabulary.cpp - term compilation and candidate spans for
// vocabulary rescoring. See vocabulary.h; the acoustic scoring lives in
// decoder.cpp beside the predictor and joint graphs it reuses.

#include "vocabulary.h"

#include "transcribe-log.h"
#include "transcribe-tokenizer.h"
#include "transcribe/parakeet.h"

#include <algorithm>
#include <cstring>

namespace transcribe::parakeet {

namespace {

constexpr const char k_sp_marker[]   = "\xE2\x96\x81";
constexpr size_t     k_sp_marker_len = 3;

bool has_alnum(const std::string & text) {
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c >= 0x80 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            return true;
        }
    }
    return false;
}

bool is_special_piece(const Tokenizer & tok, int id) {
    if (tok.is_strippable_special(id)) {
        return true;
    }
    const std::string & piece = tok.token(id);
    return piece.size() >= 2 && piece.front() == '<' && piece.back() == '>';
}

std::string trim(const std::string & text) {
    size_t a = 0;
    size_t b = text.size();
    while (a < b && (text[a] == ' ' || text[a] == '\t')) {
        ++a;
    }
    while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\t')) {
        --b;
    }
    return text.substr(a, b - a);
}

bool spans_overlap(const VocabularyCandidate & a, const VocabularyCandidate & b) {
    return a.first < b.end && b.first < a.end;
}

int vocabulary_code_points(const std::string & text) {
    int count = 0;
    for (const char ch : text) {
        if ((static_cast<unsigned char>(ch) & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

std::string vocabulary_span_text(const std::vector<VocabularyWord> & words, const VocabularyCandidate & c) {
    std::string text;
    for (const VocabularyWord & word : words) {
        if (word.first >= c.first && word.first < c.end) {
            text += text.empty() ? word.text : " " + word.text;
        }
    }
    return text;
}

bool add_term(const Tokenizer & tok, const std::string & raw, VocabularyBias & out) {
    const std::string text = trim(raw);
    if (text.empty()) {
        return false;
    }
    if (text.size() > static_cast<size_t>(k_vocab_max_term_bytes)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet vocabulary: skipping a term longer than %d bytes",
                k_vocab_max_term_bytes);
        return false;
    }
    VocabularyTerm term;
    term.text = text;
    if (tok.encode_sentencepiece_bpe(text, term.ids, 0, -1, true) != TRANSCRIBE_OK || term.ids.empty()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet vocabulary: could not encode \"%s\"; skipping it", text.c_str());
        return false;
    }
    for (const int32_t id : term.ids) {
        if (id < 0 || is_special_piece(tok, id)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet vocabulary: \"%s\" has characters the model cannot write",
                    text.c_str());
            return false;
        }
    }
    if (static_cast<int>(term.ids.size()) > k_vocab_max_term_tokens) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet vocabulary: \"%s\" is more than %d pieces; skipping it",
                text.c_str(), k_vocab_max_term_tokens);
        return false;
    }
    term.letters  = vocabulary_letters(text);
    term.skeleton = vocabulary_skeleton(term.letters);
    if (term.letters.empty()) {
        return false;
    }
    out.terms.push_back(std::move(term));
    return true;
}

}  // namespace

void VocabularyTree::add(const std::vector<int32_t> & ids, int term) {
    if (nodes.empty()) {
        nodes.emplace_back();
    }
    int node = 0;
    for (const int32_t id : ids) {
        int next = child(node, id);
        if (next < 0) {
            next = static_cast<int>(nodes.size());
            nodes[static_cast<size_t>(node)].children.emplace_back(id, next);
            nodes.emplace_back();
        }
        node = next;
    }
    nodes[static_cast<size_t>(node)].end  = true;
    nodes[static_cast<size_t>(node)].term = term;
    for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i) {
        int rem = 0;
        for (const auto & [cid, child_idx] : nodes[static_cast<size_t>(i)].children) {
            (void) cid;
            rem = std::max(rem, 1 + nodes[static_cast<size_t>(child_idx)].max_rem);
        }
        nodes[static_cast<size_t>(i)].max_rem = rem;
    }
}

int VocabularyTree::child(int node, int32_t token) const {
    if (node < 0 || node >= static_cast<int>(nodes.size())) {
        return -1;
    }
    for (const auto & [id, next] : nodes[static_cast<size_t>(node)].children) {
        if (id == token) {
            return next;
        }
    }
    return -1;
}

std::string vocabulary_letters(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80) {
            out.push_back(ch);
        }
    }
    return out;
}

std::string vocabulary_skeleton(const std::string & letters) {
    auto is_vowel = [](char c) {
        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
    };
    std::string out;
    out.reserve(letters.size());
    auto push = [&](char c) {
        if (out.empty() || out.back() != c) {
            out.push_back(c);
        }
    };
    for (size_t i = 0; i < letters.size(); ++i) {
        const char c = letters[i];
        if (i == 0 && (is_vowel(c) || c == 'y')) {
            out.push_back('*');
            continue;
        }
        switch (c) {
            case 'a':
            case 'e':
            case 'i':
            case 'o':
            case 'u':
            case 'y':
            case 'w':
                break;
            case 'h':
                if (i == 0) {
                    push('h');
                }
                break;
            case 'b':
            case 'v':
                push('p');
                break;
            case 'd':
                push('t');
                break;
            case 'g':
            case 'c':
            case 'q':
                push('k');
                break;
            case 'z':
                push('s');
                break;
            case 'x':
                push('k');
                push('s');
                break;
            case 'p':
                if (i + 1 < letters.size() && letters[i + 1] == 'h') {
                    push('f');
                    ++i;
                } else {
                    push('p');
                }
                break;
            default:
                push(c);
                break;
        }
    }
    return out;
}

int vocabulary_edit_distance(const std::string & a, const std::string & b) {
    std::vector<int> prev(b.size() + 1);
    std::vector<int> cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) {
        prev[j] = static_cast<int>(j);
    }
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j) {
            const int sub = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            cur[j]        = std::min({ prev[j] + 1, cur[j - 1] + 1, sub });
        }
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

transcribe_status compile_vocabulary(const Tokenizer &             tok,
                                     const transcribe_run_params * params,
                                     VocabularyBias &              out) {
    out = VocabularyBias{};
    if (params == nullptr) {
        return TRANSCRIBE_OK;
    }
    const transcribe_parakeet_vocabulary_ext * ext = nullptr;
    if (params->family != nullptr) {
        if (const transcribe_status st = transcribe_ext_check(params->family, TRANSCRIBE_EXT_KIND_PARAKEET_VOCABULARY,
                                                              sizeof(struct transcribe_parakeet_vocabulary_ext));
            st != TRANSCRIBE_OK) {
            return st;
        }
        ext = reinterpret_cast<const transcribe_parakeet_vocabulary_ext *>(params->family);
        if (ext->n_sounds_like < 0 ||
            (ext->n_sounds_like > 0 && (ext->sounds_like == nullptr || ext->sounds_like_term == nullptr)) ||
            ext->n_contextual_terms < 0 || (ext->n_contextual_terms > 0 && ext->contextual_terms == nullptr)) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    out.boost = (ext != nullptr && ext->boost >= 0.0f) ? ext->boost : k_vocab_default_boost;
    if (params->vocabulary == nullptr || params->n_vocabulary <= 0 || out.boost <= 0.0f) {
        return TRANSCRIBE_OK;
    }

    // Original index -> compiled index, for the spellings.
    std::vector<int> compiled(static_cast<size_t>(params->n_vocabulary), -1);
    for (int i = 0; i < params->n_vocabulary; ++i) {
        if (static_cast<int>(out.terms.size()) >= k_vocab_max_terms) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet vocabulary: using the first %d terms", k_vocab_max_terms);
            break;
        }
        const char * term = params->vocabulary[i];
        if (term != nullptr && add_term(tok, term, out)) {
            compiled[static_cast<size_t>(i)] = static_cast<int>(out.terms.size()) - 1;
        }
    }
    if (!out.terms.empty()) {
        out.tree.nodes.assign(1, VocabularyTree::Node{});
        out.tree.piece_kind.assign(static_cast<size_t>(std::max(tok.n_tokens(), 0)), VocabularyTree::k_other);
        for (int id = 0; id < tok.n_tokens(); ++id) {
            if (is_special_piece(tok, id)) {
                continue;
            }
            const std::string & piece = tok.token(id);
            if (piece.size() >= k_sp_marker_len && std::memcmp(piece.data(), k_sp_marker, k_sp_marker_len) == 0) {
                out.tree.piece_kind[static_cast<size_t>(id)] = VocabularyTree::k_word_start;
            } else if (has_alnum(piece)) {
                out.tree.piece_kind[static_cast<size_t>(id)] = VocabularyTree::k_word_continue;
            }
        }
        for (size_t t = 0; t < out.terms.size(); ++t) {
            out.tree.add(out.terms[t].ids, static_cast<int>(t));
        }
    }
    if (ext != nullptr) {
        for (int i = 0; i < ext->n_sounds_like; ++i) {
            if (static_cast<int>(out.spellings.size()) >= k_vocab_max_spellings) {
                break;
            }
            const int32_t owner = ext->sounds_like_term[i];
            if (owner < 0 || owner >= params->n_vocabulary || compiled[static_cast<size_t>(owner)] < 0 ||
                ext->sounds_like[i] == nullptr) {
                continue;
            }
            const std::string raw = ext->sounds_like[i];
            if (raw.size() > static_cast<size_t>(k_vocab_max_term_bytes)) {
                continue;
            }
            VocabularySpelling spelling;
            spelling.letters = vocabulary_letters(raw);
            spelling.term    = compiled[static_cast<size_t>(owner)];
            if (!spelling.letters.empty()) {
                if (vocabulary_code_points(spelling.letters) >= 2) {
                    out.terms[static_cast<size_t>(spelling.term)].allow_short_fuzzy = true;
                }
                out.spellings.push_back(std::move(spelling));
            }
        }
        for (int i = 0; i < ext->n_contextual_terms; ++i) {
            const int32_t owner = ext->contextual_terms[i];
            if (owner >= 0 && owner < params->n_vocabulary && compiled[static_cast<size_t>(owner)] >= 0) {
                out.terms[static_cast<size_t>(compiled[static_cast<size_t>(owner)])].allow_short_fuzzy = true;
            }
        }
    }
    return TRANSCRIBE_OK;
}

std::vector<VocabularyWord> vocabulary_words(const Tokenizer & tok, const std::vector<TdtToken> & tokens) {
    std::vector<VocabularyWord> words;
    VocabularyWord              cur;
    bool                        open  = false;
    auto                        close = [&](int end) {
        if (!open) {
            return;
        }
        cur.end = end;
        // Leave a trailing possessive "'s" outside the core ("Avatar's" ->
        // core "Avatar"), so rescoring scores the stem up to the apostrophe
        // and keeps "'s" intact on replacement.
        if (cur.core_end >= cur.first + 3) {
            const int a_id = tokens[static_cast<size_t>(cur.core_end - 2)].id;
            const int s_id = tokens[static_cast<size_t>(cur.core_end - 1)].id;
            if (tok.decode(&a_id, 1) == "'" && vocabulary_letters(tok.decode(&s_id, 1)) == "s") {
                cur.core_end -= 2;
            }
        }
        if (cur.core_end > cur.first) {
            std::vector<int> ids;
            for (int i = cur.first; i < cur.core_end; ++i) {
                ids.push_back(tokens[static_cast<size_t>(i)].id);
            }
            cur.text = trim(tok.decode(ids.data(), static_cast<int>(ids.size())));
        }
        words.push_back(cur);
        open = false;
    };
    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
        const int id = tokens[static_cast<size_t>(i)].id;
        if (is_special_piece(tok, id)) {
            close(i);
            continue;
        }
        const std::string & piece = tok.token(id);
        const bool          starts =
            !open || (piece.size() >= k_sp_marker_len && std::memcmp(piece.data(), k_sp_marker, k_sp_marker_len) == 0);
        if (starts) {
            close(i);
            cur          = VocabularyWord{};
            cur.first    = i;
            cur.core_end = i;
            open         = true;
        }
        // Trailing punctuation stays outside the core; a letter after
        // punctuation inside one word ("don't") pulls the core forward.
        if (has_alnum(tok.decode(&id, 1))) {
            cur.core_end = i + 1;
        }
    }
    close(static_cast<int>(tokens.size()));
    return words;
}

bool vocabulary_span_matches_spelling(const VocabularyBias & bias, int term_index, const std::string & letters) {
    for (const VocabularySpelling & s : bias.spellings) {
        if (s.term == term_index && s.letters == letters && vocabulary_code_points(s.letters) >= 2) {
            return true;
        }
    }
    return false;
}

std::vector<VocabularyCandidate> resolve_vocabulary_spellings(const std::vector<VocabularyCandidate> & candidates,
                                                              const std::vector<VocabularyWord> &      words,
                                                              const VocabularyBias &                   bias) {
    std::vector<VocabularyCandidate> ordered;
    for (const VocabularyCandidate & c : candidates) {
        if (c.spelling) {
            ordered.push_back(c);
        }
    }
    if (ordered.empty()) {
        return ordered;
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](const VocabularyCandidate & a, const VocabularyCandidate & b) {
        const int la = a.end - a.first;
        const int lb = b.end - b.first;
        if (la != lb) {
            return la > lb;
        }
        return a.first < b.first;
    });
    std::vector<VocabularyCandidate> chosen;
    for (const VocabularyCandidate & c : ordered) {
        bool overlaps = false;
        for (const VocabularyCandidate & other : chosen) {
            overlaps = overlaps || spans_overlap(c, other);
        }
        if (!overlaps) {
            chosen.push_back(c);
        }
    }
    std::sort(chosen.begin(), chosen.end(),
              [](const VocabularyCandidate & a, const VocabularyCandidate & b) { return a.first < b.first; });
    for (const VocabularyCandidate & c : chosen) {
        log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "parakeet vocabulary: \"%s\" for \"%s\" -> replace (sounds like)",
                bias.terms[static_cast<size_t>(c.term)].text.c_str(), vocabulary_span_text(words, c).c_str());
    }
    return chosen;
}

void splice_vocabulary_replacements(const std::vector<VocabularyCandidate> & chosen,
                                    const VocabularyBias &                   bias,
                                    std::vector<TdtToken> &                  tokens) {
    if (chosen.empty()) {
        return;
    }
    std::vector<TdtToken> out;
    out.reserve(tokens.size() + 16);
    int i = 0;
    for (const VocabularyCandidate & c : chosen) {
        for (; i < c.first; ++i) {
            out.push_back(tokens[static_cast<size_t>(i)]);
        }
        const TdtToken & first = tokens[static_cast<size_t>(c.first)];
        const TdtToken & lastk = tokens[static_cast<size_t>(c.end - 1)];
        float            p     = 1.0f;
        for (int k = c.first; k < c.end; ++k) {
            p = std::min(p, tokens[static_cast<size_t>(k)].p);
        }
        const auto & ids  = bias.terms[static_cast<size_t>(c.term)].ids;
        const int    n    = static_cast<int>(ids.size());
        const int    span = lastk.step_at_emit - first.step_at_emit;
        for (int k = 0; k < n; ++k) {
            TdtToken t;
            t.id              = ids[static_cast<size_t>(k)];
            t.p               = p;
            t.step_at_emit    = first.step_at_emit + (n > 1 ? span * k / (n - 1) : 0);
            t.duration_frames = (k == n - 1) ? lastk.duration_frames : 1;
            out.push_back(t);
        }
        i = c.end;
    }
    for (; i < static_cast<int>(tokens.size()); ++i) {
        out.push_back(tokens[static_cast<size_t>(i)]);
    }
    tokens.swap(out);
}

void apply_vocabulary_spellings(const std::vector<VocabularyWord> & words,
                                const VocabularyBias &              bias,
                                std::vector<TdtToken> &             tokens) {
    if (!bias.active() || bias.spellings.empty() || tokens.empty()) {
        return;
    }
    const std::vector<VocabularyCandidate> chosen =
        resolve_vocabulary_spellings(find_vocabulary_candidates(words, bias), words, bias);
    splice_vocabulary_replacements(chosen, bias, tokens);
}

void force_vocabulary_spellings(const Tokenizer & tok, const VocabularyBias & bias, std::vector<TdtToken> & tokens) {
    if (!bias.active() || bias.spellings.empty() || tokens.empty()) {
        return;
    }
    apply_vocabulary_spellings(vocabulary_words(tok, tokens), bias, tokens);
}

namespace {

bool is_inflection_suffix(const std::string & stem, const std::string & rest) {
    if (rest == "s" || rest == "es" || rest == "ed" || rest == "ing" || rest == "er" || rest == "ers") {
        return true;
    }
    return rest == "d" && !stem.empty() && stem.back() == 'e';
}

float vocabulary_fuzzy_rank(const VocabularyBias & bias, int term_index, const std::string & letters) {
    const VocabularyTerm & term = bias.terms[static_cast<size_t>(term_index)];
    if (vocabulary_span_matches_spelling(bias, term_index, letters)) {
        return 0.0f;
    }
    if (letters == term.letters) {
        return 0.01f;
    }
    const int L = static_cast<int>(term.letters.size());
    const int S = static_cast<int>(letters.size());
    if (L < 3 || S * 2 < L || S > L * 2) {
        return -1.0f;
    }
    const std::string span_sk   = vocabulary_skeleton(letters);
    const int         d_letters = vocabulary_edit_distance(letters, term.letters);
    const int         d_skel    = vocabulary_edit_distance(span_sk, term.skeleton);
    if (L < k_vocab_min_fuzzy_letters) {
        if (!term.allow_short_fuzzy) {
            return -1.0f;
        }
        const bool exact_short    = (d_skel == 0 && d_letters <= 1 && std::abs(S - L) <= 1);
        const bool prefix_acronym = (S == L + 1 && letters.compare(0, static_cast<size_t>(L), term.letters) == 0);
        if (!exact_short && !prefix_acronym) {
            return -1.0f;
        }
        return static_cast<float>(d_letters) / static_cast<float>(L) + 0.5f * static_cast<float>(d_skel);
    }
    const bool same_lead = !span_sk.empty() && !term.skeleton.empty() && span_sk[0] == term.skeleton[0];
    const int  max_skel  = (term.skeleton.size() >= 5 || (L >= 6 && same_lead)) ? 1 : 0;
    if (d_letters > std::max(1, L / 3) && d_skel > max_skel) {
        return -1.0f;
    }
    return static_cast<float>(d_letters) / static_cast<float>(L) + 0.5f * static_cast<float>(d_skel);
}

}  // namespace

std::vector<VocabularyCandidate> find_vocabulary_candidates(const std::vector<VocabularyWord> & words,
                                                            const VocabularyBias &              bias) {
    std::vector<VocabularyCandidate> out;
    if (!bias.active()) {
        return out;
    }
    const int n_words = static_cast<int>(words.size());

    auto is_span = [&](int a, int n) {
        for (int k = a; k < a + n; ++k) {
            const VocabularyWord & w = words[static_cast<size_t>(k)];
            if (w.core_end <= w.first || (k < a + n - 1 && w.core_end != w.end) ||
                w.text.find_first_of("./@:\\_") != std::string::npos) {
                return false;
            }
        }
        return true;
    };
    auto span_letters = [&](int a, int n) {
        std::string letters;
        for (int k = a; k < a + n; ++k) {
            letters += vocabulary_letters(words[static_cast<size_t>(k)].text);
        }
        return letters;
    };

    for (int a = 0; a < n_words; ++a) {
        for (int n = 1; n <= k_vocab_max_span_words && a + n <= n_words && is_span(a, n); ++n) {
            const std::string letters = span_letters(a, n);
            std::string       text;
            for (int k = a; k < a + n; ++k) {
                text += (k > a ? " " : "") + words[static_cast<size_t>(k)].text;
            }
            for (int t = 0; t < static_cast<int>(bias.terms.size()); ++t) {
                const VocabularyTerm & term = bias.terms[static_cast<size_t>(t)];
                if (text == term.text || (n == 1 && letters == term.letters)) {
                    continue;
                }
                if (letters.size() > term.letters.size() &&
                    letters.compare(0, term.letters.size(), term.letters) == 0 &&
                    is_inflection_suffix(term.letters, letters.substr(term.letters.size()))) {
                    continue;
                }
                const float rank     = vocabulary_fuzzy_rank(bias, t, letters);
                const bool  spelling = vocabulary_span_matches_spelling(bias, t, letters);
                if (rank < 0.0f) {
                    continue;
                }
                if (n > 1 && !spelling) {
                    const float inner_tail = vocabulary_fuzzy_rank(bias, t, span_letters(a + 1, n - 1));
                    const float inner_head = vocabulary_fuzzy_rank(bias, t, span_letters(a, n - 1));
                    if ((inner_tail >= 0.0f && inner_tail <= rank) || (inner_head >= 0.0f && inner_head <= rank)) {
                        continue;
                    }
                }
                VocabularyCandidate c;
                c.first    = words[static_cast<size_t>(a)].first;
                c.end      = words[static_cast<size_t>(a + n - 1)].core_end;
                c.term     = t;
                c.rank     = rank;
                c.spelling = spelling;
                out.push_back(c);
            }
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const VocabularyCandidate & x, const VocabularyCandidate & y) { return x.rank < y.rank; });
    if (static_cast<int>(out.size()) > k_vocab_max_candidates) {
        out.resize(static_cast<size_t>(k_vocab_max_candidates));
    }
    return out;
}

int classify_vocabulary_span(const std::vector<VocabularyWord> & span_words,
                             const VocabularyBias &              bias,
                             int                                 term_index) {
    if (term_index < 0 || term_index >= static_cast<int>(bias.terms.size())) {
        return -1;
    }
    if (span_words.empty()) {
        return 0;
    }
    const int n = static_cast<int>(span_words.size());
    for (int k = 0; k < n; ++k) {
        const VocabularyWord & w = span_words[static_cast<size_t>(k)];
        if (w.core_end <= w.first || (k < n - 1 && w.core_end != w.end) ||
            w.text.find_first_of("./@:\\_") != std::string::npos) {
            return -1;
        }
    }
    auto span_letters = [&](int a, int len) {
        std::string letters;
        for (int k = a; k < a + len; ++k) {
            letters += vocabulary_letters(span_words[static_cast<size_t>(k)].text);
        }
        return letters;
    };
    const VocabularyTerm & term    = bias.terms[static_cast<size_t>(term_index)];
    const std::string      letters = span_letters(0, n);
    std::string            text;
    for (int k = 0; k < n; ++k) {
        text += (k > 0 ? " " : "") + span_words[static_cast<size_t>(k)].text;
    }
    if (text == term.text || (n == 1 && letters == term.letters)) {
        return -1;
    }
    if (letters.size() > term.letters.size() && letters.compare(0, term.letters.size(), term.letters) == 0 &&
        is_inflection_suffix(term.letters, letters.substr(term.letters.size()))) {
        return -1;
    }
    if (n > 1) {
        for (int a = 0; a < n; ++a) {
            for (int len = 1; len < n && a + len <= n; ++len) {
                if (span_letters(a, len) == term.letters) {
                    return -1;
                }
            }
        }
    }
    const float rank     = vocabulary_fuzzy_rank(bias, term_index, letters);
    const bool  spelling = vocabulary_span_matches_spelling(bias, term_index, letters);
    if (rank >= 0.0f) {
        if (n > 1 && !spelling) {
            const float inner_tail = vocabulary_fuzzy_rank(bias, term_index, span_letters(1, n - 1));
            const float inner_head = vocabulary_fuzzy_rank(bias, term_index, span_letters(0, n - 1));
            if ((inner_tail >= 0.0f && inner_tail <= rank) || (inner_head >= 0.0f && inner_head <= rank)) {
                return -1;
            }
        }
        return 1;
    }
    return n == 1 ? 0 : -1;
}

}  // namespace transcribe::parakeet
