#include "luna/sampler.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace luna {

// Tokens que NUNCA devem ser penalizados (EOS, fim de turno, etc).
// Os ids fixos de Qwen/Llama só valem para vocabs grandes: num vocab
// pequeno (ex: MiniGPT, 113 tokens) os ids 0-2 são caracteres comuns
// ('\n', ' ', ...) e isentá-los da penalidade de repetição mudava o
// comportamento do modelo à toa. Por isso, em vocabs <= 1000 só valem
// bos/eos do próprio modelo.
static bool is_special(int id, int vocab, int32_t bos, int32_t eos) {
    if (id == bos || id == eos) return true;
    if (vocab <= 1000) return false;
    // Qwen: bos 151643, eos 151645 (im_end)
    if (id == 151643 || id == 151645) return true;
    // Llama 3: 128000-128009 são especiais
    if (id >= 128000 && id <= 128009) return true;
    // SmolLM2: 0-2 são especiais
    if (id >= 0 && id <= 2) return true;
    return false;
}

Sampler::Sampler(SamplingParams p) : p_(p), rng_(p.seed) {}

int32_t Sampler::sample(std::vector<float>& logits, int n,
                        const std::vector<int32_t>& history) {
    if (n <= 0 || (int)logits.size() < n) return 0;

    // Sanitização local: evita que NaN/Inf nos parâmetros contaminem o
    // softmax e não altera a configuração persistida pelo chamador.
    const float top_p = std::isfinite(p_.top_p) && p_.top_p > 0.f && p_.top_p <= 1.f
        ? p_.top_p : 1.f;
    const float min_p = std::isfinite(p_.min_p) && p_.min_p > 0.f && p_.min_p < 1.f
        ? p_.min_p : 0.f;
    const int top_k = p_.top_k > 0 ? std::min(p_.top_k, n) : n;
    const float repeat_penalty = std::isfinite(p_.repeat_penalty) && p_.repeat_penalty > 0.f
        ? p_.repeat_penalty : 1.f;
    const float presence_penalty = std::isfinite(p_.presence_penalty)
        ? p_.presence_penalty : 0.f;
    const float frequency_penalty = std::isfinite(p_.frequency_penalty)
        ? p_.frequency_penalty : 0.f;
    const int repeat_last_n = std::max(0, p_.repeat_last_n);
    const bool greedy = !std::isfinite(p_.temperature) || p_.temperature <= 0.f;
    // Temperatura muito pequena fica próxima do guloso e pode transbordar
    // ao escalar logits extremos; preservamos o limite seguro anterior.
    const float temp = !greedy && p_.temperature < 0.05f ? 0.05f : p_.temperature;

    // NaN não participa de uma ordenação estrita válida; tratamos como
    // token mascarado. -Inf é preservado para permitir máscaras futuras.
    for (int i = 0; i < n; ++i) {
        if (std::isnan(logits[i])) logits[i] = -std::numeric_limits<float>::infinity();
    }

    const std::size_t first = history.size() > (std::size_t)repeat_last_n
        ? history.size() - (std::size_t)repeat_last_n : 0;
    seen_.clear();
    for (std::size_t i = first; i < history.size(); ++i) {
        const int32_t t = history[i];
        if (t >= 0 && t < n && !is_special(t, n, bos_, eos_)) seen_.push_back(t);
    }
    std::sort(seen_.begin(), seen_.end());
    for (std::size_t i = 0; i < seen_.size();) {
        std::size_t end = i + 1;
        while (end < seen_.size() && seen_[end] == seen_[i]) ++end;
        const int32_t t = seen_[i];
        if (repeat_penalty != 1.f) {
            if (logits[t] > 0.f) logits[t] /= repeat_penalty;
            else                  logits[t] *= repeat_penalty;
        }
        const float count = (float)(end - i);
        const float additive_penalty = presence_penalty + frequency_penalty * count;
        if (additive_penalty != 0.f) logits[t] -= additive_penalty;
        i = end;
    }

    // O token guloso é sempre preservado pelos filtros abaixo; evita ordenar
    // ou normalizar todo o vocabulário quando temperatura <= 0.
    if (greedy) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }

    // Cadeia equivalente aos filtros básicos do llama.cpp: top-k primeiro,
    // top-p sobre a distribuição condicional dos candidatos e min-p sobre
    // os logits restantes; temperatura é aplicada só no fim.
    idx_.resize(n);
    std::iota(idx_.begin(), idx_.end(), 0);
    if (top_k < n) {
        std::partial_sort(idx_.begin(), idx_.begin() + top_k, idx_.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });
        idx_.resize(top_k);
    }

    if (top_p < 1.f) {
        std::sort(idx_.begin(), idx_.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });

        float max_logit = logits[idx_[0]];
        auto raw_weight = [max_logit](float value) -> double {
            if (std::isinf(max_logit)) return value == max_logit ? 1.0 : 0.0;
            if (!std::isfinite(value)) return 0.0;
            return std::exp((double)value - (double)max_logit);
        };
        double sum = 0.0;
        for (int id : idx_) sum += raw_weight(logits[id]);

        if (sum > 0.0 && std::isfinite(sum)) {
            double cumulative = 0.0;
            std::size_t keep = idx_.size();
            for (std::size_t i = 0; i < idx_.size(); ++i) {
                cumulative += raw_weight(logits[idx_[i]]) / sum;
                if (cumulative >= top_p) {
                    keep = i + 1;  // top-p inclusivo: mantém o token que cruza o limite
                    break;
                }
            }
            idx_.resize(keep);
        } else {
            // Vocab inteiramente mascarado/inválido: cai para o melhor candidato.
            idx_.resize(1);
        }
    }

    if (min_p > 0.f && !idx_.empty()) {
        float max_logit = logits[idx_[0]];
        for (int id : idx_) if (logits[id] > max_logit) max_logit = logits[id];
        const float threshold = max_logit + std::log(min_p);
        const auto end = std::remove_if(idx_.begin(), idx_.end(), [&](int id) {
            return logits[id] < threshold;
        });
        idx_.erase(end, idx_.end());
    }

    if (idx_.empty()) return 0;

    float max_scaled = -std::numeric_limits<float>::infinity();
    for (int id : idx_) {
        const float scaled = logits[id] / temp;
        if (scaled > max_scaled) max_scaled = scaled;
    }
    if (!std::isfinite(max_scaled) && max_scaled < 0.f) return idx_[0];

    probs_.resize(idx_.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < idx_.size(); ++i) {
        const float scaled = logits[idx_[i]] / temp;
        double weight;
        if (std::isinf(max_scaled)) weight = scaled == max_scaled ? 1.0 : 0.0;
        else if (!std::isfinite(scaled)) weight = 0.0;
        else weight = std::exp((double)scaled - (double)max_scaled);
        probs_[i] = (float)weight;
        sum += weight;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx_[0];

    for (float& probability : probs_) probability = (float)(probability / sum);
    std::discrete_distribution<int> dist(probs_.begin(), probs_.end());
    return idx_[(std::size_t)dist(rng_)];
}

}
