#pragma once
/// @file policy_net.h
/// A trained policy net (RBPN v1 file, written by riftbound-solver's
/// python/rbsolver/export_policy.py): scores the options of a decision for
/// IsMctsAgent's PUCT priors.
///
///   state  s = ReLU(W2 · ReLU(b1 + Σ_i (x_i / scale_i) · W1[i]) + b2)
///   option a = verb[v] + card[c] + place[p] + variant[r] + sub[k] + twin[t]
///              (the parts of its action id, as action_vocab.h packs them)
///   logit    = w4 · ReLU(W3 · [s, a, (P s + p) ⊙ a] + b3) + b4
///
/// The priors are the softmax of the logits over the options given.
/// Header-only so that every executable that builds mcts_agent.cpp gets it
/// without a build change.

#include "ml/feature_extractor.h"
#include "openspiel/action_vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace riftbound {

class PolicyNet {
public:
    struct Weights {
        int dim = 0, hidden = 0, adim = 0, head = 0, max_sub = 0, max_twin = 0;
        int verbs = 0, card_keys = 0, place_keys = 0, variants = 0;
        std::vector<float> scale, w1, b1, w2, b2;
        std::vector<float> verb, card, place, variant, sub, twin;   // [n x adim]
        std::vector<float> pw, pb;                                  // [adim x hidden], [adim]
        std::vector<float> w3, b3;                                  // [head x (hidden + 2 adim)], [head]
        std::vector<float> w4;                                      // [head]
        float b4 = 0;
    };

    /// The parts of an action id (python/rbsolver/actions.py's `decode`).
    struct Parts { int verb = 0, card = 0, place = 0, variant = 0, sub = 0, twin = 0; };

    static Parts decode(int action_id) {
        using namespace openspiel;
        Parts p;
        if (action_id < 0) return p;
        const int slot = actionIdSlot(action_id);
        p.twin = actionIdTwin(action_id);
        const ActionVerb verb = slotVerb(slot);
        p.verb = static_cast<int>(verb);
        int key = slot - verbOffset(verb);
        switch (verb) {
            case ActionVerb::Play:
                p.variant = key % static_cast<int>(PlayVariant::Count);
                key /= static_cast<int>(PlayVariant::Count);
                p.card = key / kPlaceKeys;
                p.place = key % kPlaceKeys;
                break;
            case ActionVerb::StandardMove:
            case ActionVerb::HideCard:
                p.card = key / kPlaceKeys;
                p.place = key % kPlaceKeys;
                break;
            case ActionVerb::ActivateAbility:
                p.card = key / kMaxAbilitiesPerCard;
                p.sub = key % kMaxAbilitiesPerCard;
                break;
            case ActionVerb::ActivateAtTarget:
            case ActionVerb::ActivateGranted:
            case ActionVerb::ChooseOwnObject:
            case ActionVerb::ChooseOpposingObject:
            case ActionVerb::ChooseNamedCard:
            case ActionVerb::PlaceOptionalTrigger:
            case ActionVerb::DeclineOptionalTrigger:
            case ActionVerb::PayTriggeredCost:
            case ActionVerb::DeclineTriggeredCost:
            case ActionVerb::SideboardSwap:
                p.card = key;
                break;
            default:
                p.sub = key;
                break;
        }
        return p;
    }

    explicit PolicyNet(std::shared_ptr<const Weights> w) : w_(std::move(w)) {}

    /// The weights of an RBPN file, loaded once per path and shared.
    static std::shared_ptr<const Weights> load(const std::string& path) {
        static std::mutex m;
        static std::map<std::string, std::shared_ptr<const Weights>> cache;
        std::lock_guard<std::mutex> lock(m);
        if (auto it = cache.find(path); it != cache.end()) return it->second;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::invalid_argument("cannot open policy net '" + path + "'");
        char magic[4];
        f.read(magic, 4);
        auto u32 = [&] { uint32_t x = 0; f.read(reinterpret_cast<char*>(&x), 4); return static_cast<int>(x); };
        const int version = u32();
        if (!f || std::memcmp(magic, "RBPN", 4) != 0 || version != 1)
            throw std::invalid_argument("'" + path + "' is not an RBPN v1 policy net");
        auto w = std::make_shared<Weights>();
        w->dim = u32(); w->hidden = u32(); w->adim = u32(); w->head = u32();
        w->max_sub = u32(); w->max_twin = u32();
        w->verbs = u32(); w->card_keys = u32(); w->place_keys = u32(); w->variants = u32();
        if (w->dim != ml::kStateFeatureDim)
            throw std::invalid_argument("'" + path + "' has " + std::to_string(w->dim) +
                                        " features, the engine " + std::to_string(ml::kStateFeatureDim));
        if (w->verbs != static_cast<int>(openspiel::ActionVerb::Count) ||
            w->card_keys != openspiel::kCardKeys || w->place_keys != openspiel::kPlaceKeys ||
            w->variants != static_cast<int>(openspiel::PlayVariant::Count))
            throw std::invalid_argument("'" + path + "' was made for another action vocabulary");
        auto read = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(4 * n));
        };
        const size_t H = w->hidden, A = w->adim;
        read(w->scale, w->dim);
        read(w->w1, size_t(w->dim) * H);
        read(w->b1, H);
        read(w->w2, H * H);
        read(w->b2, H);
        read(w->verb, size_t(w->verbs) * A);
        read(w->card, size_t(w->card_keys) * A);
        read(w->place, size_t(w->place_keys) * A);
        read(w->variant, size_t(w->variants) * A);
        read(w->sub, size_t(w->max_sub) * A);
        read(w->twin, size_t(w->max_twin) * A);
        read(w->pw, A * H);
        read(w->pb, A);
        read(w->w3, size_t(w->head) * (H + 2 * A));
        read(w->b3, w->head);
        read(w->w4, w->head);
        f.read(reinterpret_cast<char*>(&w->b4), 4);
        if (!f) throw std::invalid_argument("'" + path + "' is truncated");
        cache[path] = w;
        return w;
    }

    /// The logits of `action_ids` (kNoActionId gets the lowest) for a decision
    /// whose state features (the decider's view) are `features`.
    std::vector<double> logits(const std::vector<float>& features, const std::vector<int>& action_ids) {
        const Weights& w = *w_;
        const int H = w.hidden, A = w.adim, K = w.head;
        h1_.assign(w.b1.begin(), w.b1.end());
        for (size_t i = 0; i < features.size(); ++i) {
            const float x = features[i];
            if (x == 0.0f) continue;
            const float xs = x / w.scale[i];
            const float* row = &w.w1[i * size_t(H)];
            for (int j = 0; j < H; ++j) h1_[j] += xs * row[j];
        }
        for (float& h : h1_) h = std::max(h, 0.0f);
        s_.assign(H, 0.0f);
        for (int k = 0; k < H; ++k) {
            const float* row = &w.w2[k * size_t(H)];
            float v = w.b2[k];
            for (int j = 0; j < H; ++j) v += row[j] * h1_[j];
            s_[k] = std::max(v, 0.0f);
        }
        // What does not depend on the option: W3's state columns, and P s + p.
        zs_.assign(K, 0.0f);
        const int in = H + 2 * A;
        for (int k = 0; k < K; ++k) {
            const float* row = &w.w3[k * size_t(in)];
            float v = w.b3[k];
            for (int j = 0; j < H; ++j) v += row[j] * s_[j];
            zs_[k] = v;
        }
        ps_.assign(A, 0.0f);
        for (int k = 0; k < A; ++k) {
            const float* row = &w.pw[k * size_t(H)];
            float v = w.pb[k];
            for (int j = 0; j < H; ++j) v += row[j] * s_[j];
            ps_[k] = v;
        }
        std::vector<double> out;
        out.reserve(action_ids.size());
        a_.resize(A);
        pa_.resize(A);
        for (int id : action_ids) {
            if (id < 0) { out.push_back(-1e9); continue; }
            const Parts p = decode(id);
            auto add = [&](const std::vector<float>& table, int index, int rows) {
                index = std::clamp(index, 0, rows - 1);
                const float* e = &table[size_t(index) * A];
                for (int j = 0; j < A; ++j) a_[j] += e[j];
            };
            std::fill(a_.begin(), a_.end(), 0.0f);
            add(w.verb, p.verb, w.verbs);
            add(w.card, p.card, w.card_keys);
            add(w.place, p.place, w.place_keys);
            add(w.variant, p.variant, w.variants);
            add(w.sub, p.sub, w.max_sub);
            add(w.twin, p.twin, w.max_twin);
            for (int j = 0; j < A; ++j) pa_[j] = ps_[j] * a_[j];
            double logit = w.b4;
            for (int k = 0; k < K; ++k) {
                const float* row = &w.w3[k * size_t(in) + H];
                float v = zs_[k];
                for (int j = 0; j < A; ++j) v += row[j] * a_[j] + row[A + j] * pa_[j];
                if (v > 0) logit += w.w4[k] * v;
            }
            out.push_back(logit);
        }
        return out;
    }

    /// Softmax of `logits`.
    static std::vector<double> softmax(const std::vector<double>& logits) {
        std::vector<double> p(logits.size());
        if (logits.empty()) return p;
        const double m = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (size_t i = 0; i < logits.size(); ++i) sum += (p[i] = std::exp(logits[i] - m));
        for (double& x : p) x /= sum;
        return p;
    }

private:
    std::shared_ptr<const Weights> w_;
    std::vector<float> h1_, s_, zs_, ps_, a_, pa_;
};

} // namespace riftbound
