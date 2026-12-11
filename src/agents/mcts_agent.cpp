#include "mcts_agent.h"

#include "core/game_state.h"
#include "core/intent.h"
#include "core/game_object.h"
#include "engine/game_engine.h"  // StepResult / StepKind
#include "engine/prompt_description.h"

#include "agents/determinizer.h"
#include "agents/policy_net.h"
#include "ml/feature_extractor.h"
#include "openspiel/action_vocab.h"
#include "openspiel/riftbound_game.h"
#include "openspiel/riftbound_state.h"

#include "open_spiel/spiel.h"
#include "open_spiel/algorithms/mcts.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace riftbound {

namespace {

// A heuristic evaluator that scores Riftbound positions directly from
// the engine state instead of running noisy random rollouts to terminal.
//
// Why: at small sim budgets (5–20), RandomRolloutEvaluator gives MCTS
// almost no useful signal — each rollout takes ~200 random actions to
// reach a terminal and the variance across rollouts swamps the
// inter-action differences MCTS is trying to compare. Empirically we
// saw MCTS-5 lose ~63% to random because the noisy rollouts left MCTS
// picking among un-differentiated children. Replacing the rollout with
// a constant-time heuristic restores the signal/budget ratio so MCTS
// at low sims can actually beat random.
//
// Heuristic (from P1's perspective):
//   • Primary: score difference, normalised to [-1, +1] by victory_score.
//   • Secondary: total on-board might (small weight) — proxies for
//     near-term scoring threat / combat advantage.
//   • Tertiary: hand size advantage (very small weight).
class RiftboundHeuristicEvaluator : public ::open_spiel::algorithms::Evaluator {
public:
    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        // Terminal: use the canonical Returns directly so MCTS sees
        // unambiguous win/loss signals at known game-ends.
        if (state.IsTerminal()) {
            return state.Returns();
        }
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        if (!rb) return {0.0, 0.0};
        const auto& s = rb->engineState();

        const auto& p1 = s.player(PlayerId::Player1);
        const auto& p2 = s.player(PlayerId::Player2);
        const double victory = std::max(1, s.mode.victory_score);

        // Score-only heuristic. A previous version added might / units /
        // hand-size signals; they appeared to mislead MCTS at low sim
        // budgets (sims=5 dropped from 37% to 20% vs random). The
        // game-winning signal is score, period — that's what the bot
        // should chase, and noisy proxies for "position strength" only
        // pollute the value estimate when the search budget is too small
        // to disentangle them via tree expansion. With more sims this
        // could be reintroduced as a tunable; today, keep it minimal.
        double val = static_cast<double>(p1.score - p2.score) / victory;
        if (val >  1.0) val =  1.0;
        if (val < -1.0) val = -1.0;
        return {val, -val};
    }

    /// Prior weight of one Intent, before normalisation (see Prior()).
    static double intentWeight(const Intent& it) {
        double w = 1.0;  // default
        switch (it.type) {
            case IntentType::PlayCard:
            case IntentType::PlayReaction:
            case IntentType::PlayActionCard:
                w = 4.0; break;
            case IntentType::AssignCombatDamage:
                w = 4.0; break;
            case IntentType::StandardMove:
                // Move to a battlefield is meaningful; move to
                // base is usually retreating / shuffling.
                if (it.move_destination.has_value() &&
                    std::holds_alternative<BattlefieldLocation>(*it.move_destination)) {
                    w = 3.0;
                } else {
                    w = 0.6;
                }
                break;
            case IntentType::ActivateAbility:
            case IntentType::ActivateReactionAbility:
            case IntentType::ActivateActionAbility:
                w = 2.5; break;
            case IntentType::MakeChoice:
                w = 1.5; break;
            case IntentType::MulliganDecision:
            case IntentType::ChooseBattlefield:
            case IntentType::PlayFirstDecision:
                w = 1.0; break;
            case IntentType::EndTurn:
            case IntentType::PassPriority:
            case IntentType::PassFocus:
                w = 0.3; break;
            case IntentType::Concede:
                w = 0.01; break;
            default:
                w = 1.0; break;
        }
        return w;
    }

    ::open_spiel::ActionsAndProbs Prior(const ::open_spiel::State& state) override {
        // Strategically-biased prior. The point at sims=5 isn't to be
        // CORRECT about action quality (5 sims aren't enough for that)
        // — it's to FOCUS the limited budget on actions that actually
        // change the game state. Random uniform priors waste sims on
        // EndTurn/Pass which add no information. By skewing the prior
        // toward plays / moves-to-battlefield / combat-damage / score-
        // changing actions, MCTSBot's UCT formula preferentially
        // expands those children first — so MCTS-5 ends up sampling
        // the meaningful moves rather than the noise moves.
        //
        // Weights (rough Riftbound intuition):
        //   Score / Conquer paths   high (winning condition)
        //   PlayCard                high (advances board)
        //   StandardMove → BF       high (toward scoring)
        //   ActivateAbility         medium-high
        //   AssignCombatDamage      high (commits combat)
        //   PlayReaction/Action     medium
        //   MakeChoice              medium (cards usually have a "right" pick)
        //   StandardMove → Base     low (defensive)
        //   EndTurn / Pass*         low (passive)
        //   Concede                 ~0 (never voluntarily)
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        ::open_spiel::ActionsAndProbs out;

        // If we can't cast or there's no Intent metadata, fall back
        // to uniform — never worse than the default.
        if (!rb) {
            auto legal = state.LegalActions();
            if (legal.empty()) return out;
            double p = 1.0 / static_cast<double>(legal.size());
            out.reserve(legal.size());
            for (auto a : legal) out.emplace_back(a, p);
            return out;
        }
        if (rb->IsTerminal()) return out;   // LegalActions() is empty

        // One id per distinct Intent (openspiel::actionIds), in ascending
        // order as RiftboundState::LegalActions gives them. An Intent the
        // engine listed twice has one id: it is counted once.
        const auto& intents = rb->legalIntents();
        const auto& engine_state = rb->engineState();
        const std::vector<int> ids = openspiel::actionIds(intents, engine_state);
        std::vector<std::pair<::open_spiel::Action, double>> weighted;
        weighted.reserve(intents.size());
        for (size_t i = 0; i < intents.size(); ++i) {
            weighted.emplace_back(static_cast<::open_spiel::Action>(ids[i]),
                                  intentWeight(intents[i]));
        }
        std::stable_sort(weighted.begin(), weighted.end(),
                         [](const auto& a, const auto& b) {
                             return a.first < b.first;
                         });
        weighted.erase(std::unique(weighted.begin(), weighted.end(),
                                   [](const auto& a, const auto& b) {
                                       return a.first == b.first;
                                   }),
                       weighted.end());
        if (weighted.empty()) return out;

        std::vector<::open_spiel::Action> legal;
        std::vector<double> weights;
        legal.reserve(weighted.size());
        weights.reserve(weighted.size());
        double total = 0.0;
        for (const auto& [action, w] : weighted) {
            legal.push_back(action);
            weights.push_back(w);
            total += w;
        }

        out.reserve(legal.size());
        if (total > 0.0) {
            for (size_t i = 0; i < legal.size(); ++i) {
                out.emplace_back(legal[i], weights[i] / total);
            }
        } else {
            // Defensive fallback — uniform.
            double p = 1.0 / static_cast<double>(legal.size());
            for (auto a : legal) out.emplace_back(a, p);
        }
        return out;
    }
};

// ─── Weighted evaluator ────────────────────────────────────────────────────
//
// Scores a position from several board signals instead of score alone. It
// keeps the move prior (Prior()) of RiftboundHeuristicEvaluator; only
// Evaluate() differs.
//
// Ordering of what matters:
//   1. winning / 2. not losing: a finished game returns exactly +1 / -1.
//      Every unfinished position is squashed into (-0.9, +0.9), so a won
//      game always beats any board.
//   3. Might on board (difference), with keyword bonuses (see mightScore)
//   4. points (difference)
//   5. cards in hand (difference)
//   6. runes on board (difference; every channeled rune, ready or not)
//   The weights below rank them; they are a first guess, meant to be tuned
//   (or learned from self-play later).
//
// Settling (IsMctsSearch::setSettleLeaves): a leaf in the middle of a chain,
// showdown or combat is misleading — the Might about to die in combat still
// counts, the points about to be scored don't yet — and so is one partway
// through playing a card (its cost or target still to choose: the card has
// left the hand but is not on the board yet). With settling on, the
// search plays the leaf's world forward with settle() until it is quiet, and
// this evaluator scores that.
class RiftboundWeightedEvaluator : public RiftboundHeuristicEvaluator {
public:
    // ---- Weights: tweak here ------------------------------------------------
    static constexpr double kWeightMight  = 0.15;  // per point of Might
    static constexpr double kWeightPoints = 0.10;  // per victory point
    static constexpr double kWeightHand   = 0.05;  // per card in hand
    static constexpr double kWeightRunes  = 0.03;  // per rune on board
    // Bonus Might per point of a keyword, where the keyword is useful:
    static constexpr double kShieldOnBattlefield = 0.5;  // Shield N at a battlefield
    static constexpr double kAssaultInBase       = 0.5;  // Assault N in base
    // (Disarm: a keyword of the next set, not in the engine yet. Once it is,
    // add "+0.5 per point while in base" in mightScore.)
    // Unfinished positions are scaled into (-kMaxNonTerminal, +kMaxNonTerminal).
    static constexpr double kMaxNonTerminal = 0.9;
    static constexpr int    kMaxSettleSteps = 200;
    // -------------------------------------------------------------------------

    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        if (state.IsTerminal()) return state.Returns();
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        if (!rb) return {0.0, 0.0};
        const double v = score(rb->engineState());
        return {v, -v};
    }

    /// Tuning without a rebuild (rbsim's :hand=X and :squash=S): the weight of
    /// a card in hand, and a divisor of the weighted sum before tanh (above 1:
    /// a gentler curve, so differences between lopsided positions stay visible).
    double hand_weight = kWeightHand;
    double squash = 1.0;

    /// Player 1's value of a (non-terminal) position, in (-0.9, +0.9).
    double score(const GameState& s) const {
        const auto& p1 = s.player(PlayerId::Player1);
        const auto& p2 = s.player(PlayerId::Player2);
        const double might  = mightScore(s, PlayerId::Player1) - mightScore(s, PlayerId::Player2);
        const double points = static_cast<double>(p1.score - p2.score);
        const double hand   = static_cast<double>(p1.hand.size()) - static_cast<double>(p2.hand.size());
        const double runes  = static_cast<double>(s.runesInBase(PlayerId::Player1).size()) -
                              static_cast<double>(s.runesInBase(PlayerId::Player2).size());
        const double x = kWeightMight * might + kWeightPoints * points +
                         hand_weight * hand + kWeightRunes * runes;
        return kMaxNonTerminal * std::tanh(x / squash);
    }

    /// Total LASTING Might of `player`'s units (base and battlefields), plus
    /// keyword bonuses. Might is taken without the Assault / Shield it gets
    /// while attacking / defending, so a unit counts the same in and out of
    /// combat; and without anything given "this turn" (temporary Might, and
    /// the temporary part of Shield / Assault), which is gone by the end of
    /// the turn: a +2 this turn on a unit that does nothing with it is worth
    /// nothing. A temporary buff that wins a fight this turn still counts, as
    /// the fight's result (leaves are settled through combat first).
    static double mightScore(const GameState& s, PlayerId player) {
        double total = 0.0;
        for (GameObjectId id : s.allUnitsControlledBy(player)) {
            const GameObject& u = s.getObject(id);
            int might = u.current_might;
            if (u.combat_designation == CombatDesignation::Attacker) might -= u.assault_value;
            if (u.combat_designation == CombatDesignation::Defender) might -= u.shield_value;
            might -= u.temp_might_bonus;
            const int shield = u.shield_value - u.temp_shield_value;
            const int assault = u.assault_value - u.temp_assault_value;
            total += std::max(might, 0);
            if (u.isAtBattlefield()) total += kShieldOnBattlefield * std::max(shield, 0);
            if (u.isAtBase())        total += kAssaultInBase * std::max(assault, 0);
        }
        return total;
    }

    /// Nothing pending: the game is at a top-level decision (main phase,
    /// mulligan or setup — not partway through playing a card, paying a cost,
    /// choosing a target or making a move), with an empty chain and no
    /// showdown or combat staged or running.
    static bool isQuiet(const openspiel::RiftboundState& state) {
        switch (state.decisionPrompt().kind) {
            case PromptKind::MainPhase:
            case PromptKind::Mulligan:
            case PromptKind::BattlefieldSetup:
                break;
            default:
                return false;   // something is half done
        }
        const GameState& s = state.engineState();
        if (!s.chain.items.empty()) return false;
        if (s.turn.ns_state != NeutralShowdownState::Neutral) return false;
        for (const auto& bf : s.battlefields) {
            if (bf.showdown_staged || bf.combat_staged ||
                bf.showdown_in_progress || bf.combat_in_progress) return false;
        }
        return true;
    }

    /// Plays `state` forward, in place, until it is quiet (or over): both
    /// players pass whenever they may, otherwise take the engine's first
    /// option (e.g. the default combat damage assignment, the first target
    /// of a card being played, "move no more units"). It assumes neither
    /// player reacts any further: a bias, but the same for every leaf. At
    /// most kMaxSettleSteps actions. In place, not on a clone: a sampled
    /// world cannot be cloned in mid-chain (it refuses to be replayed).
    ///
    /// `through_turn` >= 0 (settling past the end of the turn): a quiet main
    /// phase of that turn is not where it stops either; the turn player ends
    /// the turn there, and settling goes on to the next turn's first quiet
    /// point (after its draw and channel). So every leaf is scored "if
    /// nothing more is done this turn", whether or not it reached the end of
    /// the turn: no play looks good just for putting the opponent's
    /// start-of-turn gains beyond the search's sight.
    static void settle(openspiel::RiftboundState& state, int through_turn = -1) {
        for (int step = 0; step < kMaxSettleSteps; ++step) {
            if (state.IsTerminal()) return;
            const bool in_turn = state.engineState().turn.turn_number == through_turn;
            const bool quiet = isQuiet(state);
            if (quiet && (!in_turn || state.decisionPrompt().kind != PromptKind::MainPhase)) return;
            const std::vector<Intent> intents = state.legalIntents();   // a copy
            if (intents.empty()) return;
            const std::vector<int> ids = openspiel::actionIds(intents, state.engineState());
            size_t pick = 0;
            for (size_t i = 0; i < intents.size(); ++i) {
                const IntentType t = intents[i].type;
                if (t == IntentType::PassPriority || t == IntentType::PassFocus ||
                    (quiet && t == IntentType::EndTurn)) { pick = i; break; }
            }
            state.ApplyAction(ids[pick]);
        }
    }
};

// =============================================================================
// RiftboundNetEvaluator: a value network trained on self-play
// (python/rbsolver/train_value.py, exported by export_value.py as RBVN v1).
// It reads the engine's feature vector of a position from one player's view
// (hidden cards masked) and gives that player's value, tanh(logit / 2). A leaf
// is scored from both views, (v(P1) - v(P2)) / 2, so neither seat's sampled
// hand is trusted alone. Leaves are settled first, as for the weighted score.
// =============================================================================
class RiftboundNetEvaluator : public RiftboundHeuristicEvaluator {
public:
    struct Weights {
        int dim = 0, hidden = 0;
        std::vector<float> scale, w1, b1, w2, b2, w3;
        float b3 = 0;
    };

    explicit RiftboundNetEvaluator(std::shared_ptr<const Weights> w) : w_(std::move(w)) {}

    /// Blend: value = net_weight * net + (1 - net_weight) * `score`'s value.
    void blendWith(std::shared_ptr<RiftboundWeightedEvaluator> score, double net_weight) {
        score_ = std::move(score);
        net_weight_ = net_weight;
    }

    /// The weights of an RBVN file, loaded once per path and shared.
    static std::shared_ptr<const Weights> load(const std::string& path) {
        static std::mutex m;
        static std::map<std::string, std::shared_ptr<const Weights>> cache;
        std::lock_guard<std::mutex> lock(m);
        if (auto it = cache.find(path); it != cache.end()) return it->second;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::invalid_argument("cannot open value net '" + path + "'");
        char magic[4];
        uint32_t version = 0, dim = 0, hidden = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&dim), 4);
        f.read(reinterpret_cast<char*>(&hidden), 4);
        if (!f || std::memcmp(magic, "RBVN", 4) != 0 || version != 1)
            throw std::invalid_argument("'" + path + "' is not an RBVN v1 value net");
        if (dim != static_cast<uint32_t>(ml::kStateFeatureDim))
            throw std::invalid_argument("'" + path + "' has " + std::to_string(dim) +
                                        " features, the engine " +
                                        std::to_string(ml::kStateFeatureDim));
        auto w = std::make_shared<Weights>();
        w->dim = static_cast<int>(dim);
        w->hidden = static_cast<int>(hidden);
        auto read = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(4 * n));
        };
        read(w->scale, dim);
        read(w->w1, size_t(dim) * hidden);
        read(w->b1, hidden);
        read(w->w2, size_t(hidden) * hidden);
        read(w->b2, hidden);
        read(w->w3, hidden);
        f.read(reinterpret_cast<char*>(&w->b3), 4);
        if (!f) throw std::invalid_argument("'" + path + "' is truncated");
        cache[path] = w;
        return w;
    }

    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        if (state.IsTerminal()) return state.Returns();
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        if (!rb) return {0.0, 0.0};
        const GameState& s = rb->engineState();
        double v = (value(s, PlayerId::Player1) - value(s, PlayerId::Player2)) / 2.0;
        if (score_) v = net_weight_ * v + (1.0 - net_weight_) * score_->score(s);
        return {v, -v};
    }

    /// `player`'s value of the position, in (-1, 1).
    double value(const GameState& s, PlayerId player) {
        const Weights& w = *w_;
        ml::extractStateFeatures(s, player, openspiel::sharedCards().db, features_);
        h1_.assign(w.b1.begin(), w.b1.end());
        for (size_t i = 0; i < features_.size(); ++i) {
            const float x = features_[i];
            if (x == 0.0f) continue;
            const float xs = x / w.scale[i];
            const float* row = &w.w1[i * size_t(w.hidden)];
            for (int j = 0; j < w.hidden; ++j) h1_[j] += xs * row[j];
        }
        for (float& h : h1_) h = std::max(h, 0.0f);
        double logit = w.b3;
        for (int k = 0; k < w.hidden; ++k) {
            const float* row = &w.w2[k * size_t(w.hidden)];
            float h2 = w.b2[k];
            for (int j = 0; j < w.hidden; ++j) h2 += row[j] * h1_[j];
            if (h2 > 0) logit += w.w3[k] * h2;
        }
        return std::tanh(logit / 2.0);
    }

private:
    std::shared_ptr<const Weights> w_;
    std::shared_ptr<RiftboundWeightedEvaluator> score_;
    double net_weight_ = 1.0;
    std::vector<float> features_, h1_;
};

} // namespace

namespace {

std::string buildGameStr(const std::string& deck1,
                        const std::string& deck2,
                        uint64_t seed,
                        MatchFormat format) {
    // RiftboundGame's `seed` GameParameter is registered as int, so
    // any uint64 that doesn't fit (e.g. nondeterministic seeds from
    // std::random_device) hits OpenSpiel's CHECK_TRUE in the param
    // parser. Squash to a positive 31-bit value. Only the Game's default
    // seed is affected: the states this agent builds are given the full
    // engine seed directly.
    int seed_int = static_cast<int>(seed & 0x7FFFFFFFu);
    std::ostringstream s;
    s << "riftbound(deck1=" << deck1
      << ",deck2=" << deck2
      << ",seed=" << seed_int
      << ",game_mode=" << toString(format)   // the live game's (V1-G4)
      << ")";
    return s.str();
}

/// Keeps an OpenSpiel state in step with the live game the agent is playing
/// in, and hands out the root to search from at each decision.
///
/// The mirror is a second engine fed the live game's exact choices
/// (`GameState::action_history`) from the same decks and seed, so it is in
/// the live position down to the RNG stream, at any kind of decision —
/// including the ones a GameState copy cannot be resumed from (chain
/// priority, showdown, combat, cost payment, prompts). It only ever replays
/// the choices made since the agent's previous decision.
class LiveMirror {
public:
    LiveMirror(std::shared_ptr<const ::open_spiel::Game> game,
               uint64_t engine_seed, uint64_t rng_seed)
        : game_(std::move(game)), engine_seed_(engine_seed), rng_(rng_seed) {}

    /// The state to search from, or nullptr if this decision cannot be
    /// searched. Valid until the next call.
    const openspiel::RiftboundState* rootFor(
        const GameState& state, const std::vector<Intent>& legal_actions) {
        // An agent is not told which seat it is being asked for. The mirror
        // knows (its engine asks a seat), so leave the decider open here and
        // let the mirror supply it.
        ::riftbound::StepResult step;
        step.kind        = ::riftbound::StepKind::NeedDecision;
        step.legal       = legal_actions;
        step.perspective = PlayerId::None;

        if (!unreproducible_) {
            if (mirror_ && mirror_->syncToHistory(state, step)) {
                return mirror_.get();
            }
            mirror_ = openspiel::RiftboundState::rebuildFromHistory(
                game_, engine_seed_, state, step);
            if (mirror_) return mirror_.get();
            // The history does not reproduce the live game: the seed we were
            // given is not the engine's, or the state was edited outside the
            // engine (the play UI's god mode). That does not heal; stop
            // paying for a full replay at every decision.
            unreproducible_ = true;
        }

        // No exact copy. A snapshot can still be resumed at a top-level
        // main-phase decision — the board is right, only the future
        // shuffles are the agent's guess rather than the live game's.
        if (GameEngine::isResumableDecision(state, legal_actions)) {
            // At this decision the decider is the turn player, whom every
            // offered Intent names.
            step.perspective = decidingPlayer(state, legal_actions);
            approx_ = openspiel::RiftboundState::makeFromSnapshot(
                game_, engine_seed_, state, std::move(step),
                ::riftbound::GameResult{}, rng_());
            return approx_.get();
        }
        return nullptr;
    }

    /// For a decision that could not be searched: any legal action, chosen
    /// uniformly. (Always taking the first would be "always pass".)
    const Intent& unsearched(const std::vector<Intent>& legal_actions) {
        std::uniform_int_distribution<size_t> pick(0, legal_actions.size() - 1);
        return legal_actions[pick(rng_)];
    }

    bool exact() const { return !unreproducible_; }

private:
    std::shared_ptr<const ::open_spiel::Game> game_;
    uint64_t engine_seed_;
    std::mt19937_64 rng_;
    std::unique_ptr<openspiel::RiftboundState> mirror_;
    std::unique_ptr<openspiel::RiftboundState> approx_;
    bool unreproducible_ = false;
};

} // namespace

// ─── MctsAgent ─────────────────────────────────────────────────────────────

struct MctsAgent::Impl {
    std::shared_ptr<const ::open_spiel::Game> game;
    std::unique_ptr<::open_spiel::algorithms::MCTSBot> bot;
    int sims;
    std::unique_ptr<LiveMirror> mirror;

    Impl(std::string d1, std::string d2,
         uint64_t engine_seed, uint64_t mcts_seed, int sim_count, MatchFormat format)
        : sims(sim_count) {
        game = ::open_spiel::LoadGame(buildGameStr(d1, d2, engine_seed, format));
        if (!game) {
            throw std::runtime_error(
                "MctsAgent: LoadGame('riftbound') returned null — "
                "check deck paths and OpenSpiel registration.");
        }
        // `engine_seed` MUST equal the live engine's runGame seed: the
        // mirror replays the live game's choices on it.
        mirror = std::make_unique<LiveMirror>(game, engine_seed,
                                              mcts_seed ^ 0xA5A5A5A5u);
        // Empirical results (30-game samples vs random, miss_fortune deck,
        // uct_c=2.0):
        //   RandomRollout, n_rollouts=1, uct_c=2.0:  37%
        //   Score-only heuristic, uct_c=2.0:         43%
        //   Multi-signal heuristic, uct_c=2.0:       20% (misleading proxies)
        //   RandomRollout, n_rollouts=3, uct_c=2.0:  33% (slower; no win)
        //
        // The score-only heuristic gives the cleanest "did we score?"
        // signal and is O(1) per leaf (no rollouts). At low sim budgets
        // the variance of rollouts swamps inter-action differences;
        // a deterministic, slightly-correlated signal beats a noisy
        // strong one.
        auto evaluator = std::make_shared<RiftboundHeuristicEvaluator>();
        bot = std::make_unique<::open_spiel::algorithms::MCTSBot>(
            *game, evaluator,
            /*uct_c=*/1.4,
            /*max_simulations=*/sims,
            /*max_memory_mb=*/256,
            /*solve=*/false,
            /*seed=*/static_cast<int>(mcts_seed ^ 0x5A5A5A5A),
            /*verbose=*/false,
            // PUCT (AlphaZero-style): the formula is
            //   Q/N + c * prior * sqrt(parent_N) / (N + 1)
            // so a strategic prior in the evaluator (favoring plays /
            // moves-to-BF / combat) actually steers exploration. The
            // default UCT policy uses only visits + value and ignores
            // priors entirely — which made the prior in
            // RiftboundHeuristicEvaluator dead code. Switching here
            // brings the prior into the selection loop.
            ::open_spiel::algorithms::ChildSelectionPolicy::PUCT);
    }
};

MctsAgent::MctsAgent(std::string deck1_path,
                     std::string deck2_path,
                     std::string /*registry_path*/,
                     uint64_t    engine_seed,
                     uint64_t    mcts_seed,
                     int         sims,
                     MatchFormat format)
    : impl_(std::make_unique<Impl>(std::move(deck1_path),
                                   std::move(deck2_path),
                                   engine_seed, mcts_seed, sims, format)) {}

MctsAgent::~MctsAgent() = default;

Intent MctsAgent::selectAction(const GameState& state,
                               const std::vector<Intent>& legal_actions) {
    if (legal_actions.empty()) {
        return Intent::concede(decidingPlayer(state, legal_actions));
    }

    // The search root: a state in the live game's position whose
    // CurrentPlayer() is the player deciding here (not the turn player on
    // chain priority, showdown focus, combat damage, a second mulligan).
    const openspiel::RiftboundState* os_state =
        impl_->mirror->rootFor(state, legal_actions);

    static const bool dbg = std::getenv("RIFTBOUND_MCTS_DEBUG") != nullptr;
    if (dbg) {
        std::cerr << "[MCTS] decision_idx=" << state.decision_index
                  << " turn_player=" << static_cast<int>(state.turn.turn_player)
                  << " acting="
                  << static_cast<int>(decidingPlayer(state, legal_actions))
                  << " exact=" << impl_->mirror->exact()
                  << " legal=" << legal_actions.size();
        if (os_state && !os_state->IsTerminal()) {
            std::cerr << " clone_cur=" << os_state->CurrentPlayer()
                      << " clone_legal=" << os_state->LegalActions().size();
        }
        std::cerr << "\n";
    }

    if (!os_state || os_state->IsTerminal()) {
        if (dbg) std::cerr << "[MCTS] -> unsearched (no root for this decision)\n";
        return impl_->mirror->unsearched(legal_actions);
    }
    auto root = impl_->bot->MCTSearch(*os_state);
    if (!root) {
        if (dbg) std::cerr << "[MCTS] -> unsearched (MCTSearch null)\n";
        return impl_->mirror->unsearched(legal_actions);
    }
    ::open_spiel::Action chosen_action = root->BestChild().action;
    if (dbg) {
        std::cerr << "[MCTS] chose_action=" << chosen_action
                  << " explore=" << root->explore_count
                  << " value=" << (root->explore_count > 0
                                   ? root->total_reward / root->explore_count : 0.0)
                  << "\n";
    }
    const Intent* intent = openspiel::decodeAction(
        static_cast<int>(chosen_action), legal_actions, state);
    if (!intent) {
        if (dbg) {
            std::cerr << "[MCTS] -> fallback (decodeAction returned null; "
                      << "action " << chosen_action
                      << " not in live legal set of size "
                      << legal_actions.size() << ")";
            // The ids the live engine had on offer vs what MCTS picked.
            std::cerr << " live_ids={";
            const std::vector<int> live_ids = openspiel::actionIds(legal_actions, state);
            for (size_t i = 0; i < live_ids.size(); ++i) {
                if (i > 0) std::cerr << ",";
                std::cerr << live_ids[i];
            }
            std::cerr << "}\n";
        }
        return impl_->mirror->unsearched(legal_actions);
    }
    if (dbg) {
        std::cerr << "[MCTS] -> decoded to: " << intent->describe() << "\n";
    }
    return *intent;
}

namespace {

// ─── Information-set MCTS ──────────────────────────────────────────────────

/// Information-set MCTS: the algorithm of OpenSpiel's `ISMCTSBot`
/// (open_spiel/algorithms/is_mcts.cc) in the one configuration this agent
/// uses — UCT selection, a fresh world per simulation, nodes keyed by
/// (deciding player, ObservationString) — with four differences:
///
/// * A node's children are kept in ACTION ORDER (std::map). `ISMCTSBot` keeps
///   them in an absl::flat_hash_map and iterates it to build the tie-break
///   candidates of every UCT step and the final policy; absl seeds every
///   table from an address, so the order was not a function of the bot's
///   seed and a seeded game differed from run to run (plans/09 item 9.E2).
///   Here every choice is a function of the seed and the position only
///   (IsMctsAgentTest.TheSameSeedsPlayTheSameGame).
/// * The root is one node whose children are the options of the LIVE
///   decision (by index into its legal list), found in each world by Intent
///   equality. A world's action id for an option can name a card the world
///   drew (a prompt's object is keyed by its card), and its observation key
///   carries the offered ids; keyed like any other node the root would split
///   into one node per world.
/// * With sampled worlds, every node is keyed by what the ROOT's player
///   observes (single-observer ISMCTS), not by what the player to move
///   observes: the opponent's own observation names the cards each world drew
///   for them, so every opponent decision would be a new node in every world.
///   (Measured: keyed that way, honest ISMCTS-50 won 6 of 20 against random
///   where random itself wins 34%; keyed by the root player, 21 of 30.)
/// * The move played is the most visited root option (ties by the RNG), not
///   a draw in proportion to the visits; the visits are reported
///   (SearchSummary) for a recorder.
/// Which rune pays a point of Energy or Power: no strategy to search, so the
/// search answers it with the engine's own order (IsMctsAgent::setSearchEveryDecision).
bool isRunePayment(const Prompt& p) {
    return p.kind == PromptKind::RuneForEnergy || p.kind == PromptKind::RuneForPower;
}

class IsMctsSearch {
public:
    /// Makes the world of one simulation, at the root's decision.
    using WorldMaker = std::function<std::unique_ptr<openspiel::RiftboundState>()>;

    /// `root_player_keys`: key every node by what the ROOT's player observes
    /// (single-observer ISMCTS) instead of by what the player to move
    /// observes. With sampled worlds the opponent's own observation names the
    /// cards each world drew for them, so keyed by it every opponent decision
    /// is a new node in every world and a simulation ends at the first one.
    IsMctsSearch(uint64_t seed,
                 std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                 double uct_c, int max_simulations, bool root_player_keys)
        : rng_(seed), evaluator_(std::move(evaluator)), uct_c_(uct_c),
          max_simulations_(max_simulations), root_player_keys_(root_player_keys) {}

    std::mt19937_64& rng() { return rng_; }

    /// Answer decisions that are not worth branching on without a tree node
    /// (see isUnbranched). On by default.
    void setSkipUnbranched(bool on) { skip_unbranched_ = on; }
    bool skipsUnbranched() const { return skip_unbranched_; }

    /// Score leaves with `evaluator` from now on.
    void setEvaluator(std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator) {
        evaluator_ = std::move(evaluator);
    }
    /// The exploration constant of the tree policy (UCT's c).
    void setExploration(double c) { uct_c_ = c; }

    /// PUCT with priors from `policy` instead of UCB1 (nullptr: back to UCB1):
    /// an option's score is Q + c * P * sqrt(N) / (1 + n), Q of an unvisited
    /// option the mean of the node's visited ones; no "try each option once".
    void setPolicy(std::shared_ptr<PolicyNet> policy, double c) {
        policy_ = std::move(policy);
        puct_c_ = c;
    }

    /// Best-reply blend (0 = plain averaging, the default): see blendBestReply.
    void setBestReplyWeight(double w) { best_reply_weight_ = w; }

    /// Offer one option per group of identical ones (see distinctActions).
    /// On by default.
    void setMergeTwins(bool on) { merge_twins_ = on; }

    /// Play each leaf forward until it is quiet before scoring it
    /// (RiftboundWeightedEvaluator::settle). Off by default.
    void setSettleLeaves(bool on) { settle_leaves_ = on; }

    /// With settling: a leaf still in the turn the search started in is
    /// settled past the end of that turn (settle's `through_turn`).
    void setSettlePastTurn(bool on) { settle_past_turn_ = on; }

    /// A simulation still in the root's turn does not stop at its first new
    /// node: it keeps adding nodes (an untried option at each) until the turn
    /// is over, at most kMaxDeepenSteps more, then settles and scores. So a
    /// plan of several plays reaches the end of the turn as readily as one
    /// play does.
    void setDeepenToTurnEnd(bool on) { deepen_to_turn_end_ = on; }

    /// Record the tree of each search for dumpTree (a debugging aid: slower,
    /// off by default). `db` names the cards in the option words.
    void setRecordTree(const CardDB* db) { record_db_ = db; }

    /// The last search's tree as indented text, `max_depth` decisions deep,
    /// options with fewer than `min_visits` visits left out. Each node is
    /// described from its decider's view in the world that first reached it
    /// (a sampled world: the opponent's cards there are guesses). Values are
    /// the mean return for the player deciding at that node.
    std::string dumpTree(int max_depth, int min_visits) const {
        std::ostringstream o;
        if (!record_db_) return "tree not recorded\n";
        o << describe(kRootKey) << "  (" << totalVisits(root_) << " visits)\n";
        printChildren(o, kRootKey, root_, 1, max_depth, min_visits, "");
        return o.str();
    }

    /// Search the decision whose options are `live_legal`, one world per
    /// simulation from `make_world`.
    SearchSummary step(const WorldMaker& make_world, const std::vector<Intent>& live_legal) {
        nodes_.clear();
        root_.clear();
        root_prior_.clear();
        info_.clear();
        edges_.clear();
        SearchSummary out;
        out.searched = true;
        for (int sim = 0; sim < max_simulations_; ++sim) {
            std::unique_ptr<openspiel::RiftboundState> world = make_world();
            root_turn_ = world->engineState().turn.turn_number;
            deepen_steps_ = 0;
            simulateRoot(*world, live_legal);
            ++out.simulations;
        }
        out.visits.assign(live_legal.size(), 0);
        out.value.assign(live_legal.size(), 0.0);
        int total = 0;
        double sum = 0.0;
        for (const auto& [index, child] : root_) {
            out.visits[index] = child.visits;
            out.value[index] = child.visits > 0 ? child.return_sum / child.visits : 0.0;
            total += child.visits;
            sum += child.return_sum;
        }
        out.root_value = total > 0 ? sum / total : 0.0;
        // Most visited, ties broken by the RNG.
        int best = -1;
        std::vector<int> tied;
        for (const auto& [index, child] : root_) {
            if (child.visits > best) { best = child.visits; tied.assign(1, index); }
            else if (child.visits == best) tied.push_back(index);
        }
        if (tied.empty()) {
            out.chosen = 0;
        } else {
            std::uniform_int_distribution<size_t> dist(0, tied.size() - 1);
            out.chosen = tied[tied.size() == 1 ? 0 : dist(rng_)];
        }
        return out;
    }

private:
    using Key = std::pair<::open_spiel::Player, std::string>;
    struct Child {
        int visits = 0;
        double return_sum = 0.0;
    };
    struct Node {
        std::map<::open_spiel::Action, Child> children;   // ordered: see the class comment
        /// Per option: in how many of this node's visits it was legal (only
        /// counted while the best-reply blend is on). An option the decider
        /// always has (pass) has availability 1.
        std::map<::open_spiel::Action, int> available;
        /// PUCT priors by action, computed in the first world that reached the
        /// node (an action seen only in a later world gets its prior then).
        std::map<::open_spiel::Action, double> prior;
        int total_visits = kUnexpanded;
    };
    static constexpr int kUnexpanded = -1;
    static constexpr double kTieTolerance = 1e-5;

    Key keyOf(const ::open_spiel::State& state) const {
        return {state.CurrentPlayer(), root_player_keys_ ? state.ObservationString(root_player_)
                                                         : state.ObservationString()};
    }

    /// One simulation from the root: choose among the live options (by
    /// index), play that option in this world, continue below.
    void simulateRoot(openspiel::RiftboundState& world, const std::vector<Intent>& live_legal) {
        if (world.IsTerminal()) return;
        const ::open_spiel::Player player = world.CurrentPlayer();
        root_player_ = player;
        const std::vector<Intent> intents = world.legalIntents();   // a copy: valid past ApplyAction
        const std::vector<int> ids = openspiel::actionIds(intents, world.engineState());
        // The world's action id of each live option it offers.
        std::map<int, ::open_spiel::Action> offered;
        for (size_t i = 0; i < live_legal.size(); ++i) {
            for (size_t j = 0; j < intents.size(); ++j) {
                if (intents[j] == live_legal[i]) {
                    offered[static_cast<int>(i)] = ids[j];
                    break;
                }
            }
        }
        if (offered.empty()) return;
        if (merge_twins_) {
            // Identical options (two copies of a card in the same state): only
            // the first of each group is searched. Descriptions are the
            // decider's view, the same in every world, so every world keeps
            // the same live options.
            const std::vector<::open_spiel::Action> keep = distinctActions(world);
            for (auto it = offered.begin(); it != offered.end();) {
                if (std::binary_search(keep.begin(), keep.end(), it->second)) ++it;
                else it = offered.erase(it);
            }
        }
        if (record_db_) {
            NodeInfo& info = info_[kRootKey];
            if (info.header.empty()) info.header = headerOf(world);
            const PromptDescription d = describePrompt(world.engineState(), world.decisionPrompt(),
                                                       intents, seatOf(player), *record_db_);
            for (const auto& [index, action] : offered) {
                if (info.labels.count(index)) continue;
                for (const auto& opt : d.options)
                    if (opt.action_id == action) { info.labels[index] = opt.text; break; }
            }
        }

        int chosen = -1;
        bool untried = false;
        for (const auto& [index, action] : offered) {
            if (root_.find(index) == root_.end()) { untried = true; break; }
        }
        if (policy_) {
            std::vector<int> keys;
            std::vector<::open_spiel::Action> actions;
            for (const auto& [index, action] : offered) { keys.push_back(index); actions.push_back(action); }
            fillPriors(root_prior_, keys, actions, world);
            chosen = selectPuct(root_, root_prior_, keys);
        } else if (untried) {
            std::vector<int> order;
            for (const auto& [index, action] : offered) order.push_back(index);
            std::shuffle(order.begin(), order.end(), rng_);
            for (int index : order) {
                if (root_.find(index) == root_.end()) { chosen = index; break; }
            }
        } else {
            int total = 0;
            for (const auto& [index, action] : offered) total += root_[index].visits;
            std::vector<int> candidates;
            double best = -std::numeric_limits<double>::infinity();
            std::vector<std::pair<int, double>> values;
            for (const auto& [index, action] : offered) {
                const Child& c = root_[index];
                const double v = c.return_sum / c.visits +
                    uct_c_ * std::sqrt(std::log(static_cast<double>(std::max(total, 1))) / c.visits);
                values.emplace_back(index, v);
                best = std::max(best, v);
            }
            for (const auto& [index, v] : values)
                if (v > best - kTieTolerance) candidates.push_back(index);
            std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
            chosen = candidates[candidates.size() == 1 ? 0 : dist(rng_)];
        }
        root_[chosen].visits++;
        world.ApplyAction(offered[chosen]);
        pending_edge_ = {kRootKey, chosen};
        const std::vector<double> returns = simulate(world);
        root_[chosen].return_sum += returns[player];
    }

    std::vector<double> simulate(::open_spiel::State& state) {
        std::map<std::string, int> auto_played;
        if (skip_unbranched_) playUnbranched(state, record_db_ ? &auto_played : nullptr);
        if (record_db_) recordEdge(state, auto_played);
        if (state.IsTerminal()) return state.Returns();

        const std::vector<::open_spiel::Action> legal = distinctActions(state);
        const ::open_spiel::Player player = state.CurrentPlayer();
        const Key key = keyOf(state);
        if (record_db_) recordNode(key, state, legal);
        // std::map nodes: a reference stays valid while deeper simulations
        // insert more.
        Node& node = nodes_[key];
        bool deepen = false;
        if (node.total_visits == kUnexpanded) {
            node.total_visits = 0;              // stepped out of the tree: expand
            // Searching to the end of the turn: still in the root's turn, the
            // simulation goes on choosing (an untried option at each new
            // node) instead of stopping at its first new node.
            deepen = deepen_to_turn_end_ && deepen_steps_ < kMaxDeepenSteps &&
                     turnOf(state) == root_turn_;
            if (deepen) {
                ++deepen_steps_;
            } else {
                if (settle_leaves_) {
                    // The world is this simulation's own: settling it in place is safe.
                    if (auto* rb = dynamic_cast<openspiel::RiftboundState*>(&state)) {
                        RiftboundWeightedEvaluator::settle(*rb, settle_past_turn_ ? root_turn_ : -1);
                        if (state.IsTerminal()) return state.Returns();
                    }
                }
                return evaluator_->Evaluate(state);
            }
        }

        ::open_spiel::Action chosen = ::open_spiel::kInvalidAction;
        // An action not tried yet, in a shuffled order so the move order does
        // not bias which is tried first. (In different worlds one node can
        // offer different actions; only those offered here are candidates.)
        bool untried = false;
        for (::open_spiel::Action a : legal) {
            if (node.children.find(a) == node.children.end()) { untried = true; break; }
        }
        if (policy_) {
            std::vector<::open_spiel::Action> keys(legal.begin(), legal.end());
            fillPriors(node.prior, keys, legal, state);
            chosen = selectPuct(node.children, node.prior, keys);
        } else if (untried) {
            std::vector<::open_spiel::Action> order = legal;
            std::shuffle(order.begin(), order.end(), rng_);
            for (::open_spiel::Action a : order) {
                if (node.children.find(a) == node.children.end()) { chosen = a; break; }
            }
        }
        if (chosen == ::open_spiel::kInvalidAction) chosen = selectUct(node, legal);

        // Count the visit before descending: with imperfect recall the same
        // (node, action) can come up again inside this simulation.
        node.total_visits++;
        node.children[chosen].visits++;
        if (best_reply_weight_ > 0)
            for (::open_spiel::Action a : legal) node.available[a]++;

        state.ApplyAction(chosen);
        pending_edge_ = {key, chosen};
        std::vector<double> returns = simulate(state);
        node.children[chosen].return_sum += returns[player];
        if (best_reply_weight_ > 0) blendBestReply(node, player, returns);
        return returns;
    }

    /// The value of `node` to its decider if the decider takes the best option
    /// it has in the world: options from best to worst (mean return, only
    /// those with kBestReplyMinVisits visits or more), each counted with the
    /// chance it is available and no better one is. An option available in
    /// every visit (pass) ends the chain. nullopt while no option qualifies.
    std::optional<double> bestReplyValue(const Node& node) const {
        std::vector<std::pair<double, double>> opts;   // (mean, availability)
        for (const auto& [a, c] : node.children) {
            if (c.visits < kBestReplyMinVisits) continue;
            const auto it = node.available.find(a);
            const int avail = it == node.available.end() ? 0 : it->second;
            const double p = std::min(1.0, double(avail) / std::max(node.total_visits, 1));
            opts.push_back({c.return_sum / c.visits, p});
        }
        if (opts.empty()) return std::nullopt;
        std::sort(opts.begin(), opts.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        double value = 0.0, none_better = 1.0;
        for (const auto& [mean, p] : opts) {
            value += none_better * p * mean;
            none_better *= (1.0 - p);
            if (none_better <= 0.0) break;
        }
        // Worlds where no qualifying option was available: renormalise.
        if (none_better >= 1.0) return std::nullopt;
        return value / (1.0 - none_better);
    }

    /// Pass up (1 - w) * this simulation's return + w * the node's best-reply
    /// value, so a parent's average leans toward what the decider here would
    /// really do instead of every option it was made to try.
    void blendBestReply(const Node& node, ::open_spiel::Player player,
                        std::vector<double>& returns) const {
        const std::optional<double> best = bestReplyValue(node);
        if (!best || returns.size() != 2) return;
        const double w = best_reply_weight_;
        const double mine = (1.0 - w) * returns[player] + w * *best;
        returns[player] = mine;
        returns[1 - player] = -mine;   // two players, zero sum
    }

    /// Fill `prior` for the `keys` it lacks: the policy's softmax over all of
    /// `actions` (parallel to `keys`) in `state`, from its decider's view.
    template <class K>
    void fillPriors(std::map<K, double>& prior, const std::vector<K>& keys,
                    const std::vector<::open_spiel::Action>& actions, const ::open_spiel::State& state) {
        bool missing = false;
        for (const K& k : keys) if (!prior.count(k)) { missing = true; break; }
        if (!missing) return;
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        std::vector<double> p(keys.size(), 1.0 / std::max<size_t>(keys.size(), 1));
        if (rb) {
            ml::extractStateFeatures(rb->engineState(), seatOf(state.CurrentPlayer()),
                                     openspiel::sharedCards().db, policy_features_);
            std::vector<int> ids(actions.begin(), actions.end());
            p = PolicyNet::softmax(policy_->logits(policy_features_, ids));
        }
        for (size_t i = 0; i < keys.size(); ++i) prior.emplace(keys[i], p[i]);
    }

    /// PUCT: argmax over `keys` of Q + c * P * sqrt(N) / (1 + n); Q of an
    /// unvisited option is the mean of the visited ones (0 if none).
    template <class K>
    K selectPuct(const std::map<K, Child>& children, const std::map<K, double>& prior,
                 const std::vector<K>& keys) {
        int total = 0, visited = 0;
        double sum = 0;
        for (const K& k : keys) {
            const auto it = children.find(k);
            if (it == children.end() || it->second.visits == 0) continue;
            total += it->second.visits;
            sum += it->second.return_sum;
            visited += it->second.visits;
        }
        const double fpu = visited > 0 ? sum / visited : 0.0;
        const double root_n = std::sqrt(static_cast<double>(std::max(total, 1)));
        double best = -std::numeric_limits<double>::infinity();
        std::vector<std::pair<K, double>> values;
        for (const K& k : keys) {
            const auto it = children.find(k);
            const int n = it == children.end() ? 0 : it->second.visits;
            const double q = n > 0 ? it->second.return_sum / n : fpu;
            const auto pit = prior.find(k);
            const double p = pit == prior.end() ? 1.0 / keys.size() : pit->second;
            const double v = q + puct_c_ * p * root_n / (1 + n);
            values.emplace_back(k, v);
            best = std::max(best, v);
        }
        std::vector<K> candidates;
        for (const auto& [k, v] : values) if (v > best - kTieTolerance) candidates.push_back(k);
        if (candidates.size() == 1) return candidates.front();
        std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
        return candidates[dist(rng_)];
    }

    ::open_spiel::Action selectUct(const Node& node,
                                   const std::vector<::open_spiel::Action>& legal) {
        double best = -std::numeric_limits<double>::infinity();
        std::vector<std::pair<::open_spiel::Action, double>> values;
        values.reserve(legal.size());
        for (::open_spiel::Action action : legal) {   // ascending, like the map
            const Child& child = node.children.at(action);
            const double value = child.return_sum / child.visits +
                uct_c_ * std::sqrt(std::log(static_cast<double>(node.total_visits)) /
                                   child.visits);
            values.emplace_back(action, value);
            best = std::max(best, value);
        }
        std::vector<::open_spiel::Action> candidates;
        for (const auto& [action, value] : values)
            if (value > best - kTieTolerance) candidates.push_back(action);
        if (candidates.size() == 1) return candidates.front();
        std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
        return candidates[dist(rng_)];
    }

    /// Plays forward through decisions the search does not branch on: one
    /// legal action, or a rune payment (the engine's first option, the order
    /// it would take the runes in). Each would otherwise cost a tree node and
    /// end a simulation at a leaf that differs from its parent in nothing the
    /// evaluator reads.
    /// `played`, when given, counts what was played through, by prompt kind.
    void playUnbranched(::open_spiel::State& state, std::map<std::string, int>* played = nullptr) {
        auto* rb = dynamic_cast<openspiel::RiftboundState*>(&state);
        while (!state.IsTerminal()) {
            // Distinct options: a decision between identical copies only is
            // not a decision either.
            const std::vector<::open_spiel::Action> legal = distinctActions(state);
            if (played && rb && (legal.size() == 1 || isRunePayment(rb->decisionPrompt())))
                ++(*played)[toString(rb->decisionPrompt().kind)];
            if (legal.size() == 1) {
                state.ApplyAction(legal.front());
                continue;
            }
            if (rb && isRunePayment(rb->decisionPrompt())) {
                const std::vector<int> ids =
                    openspiel::actionIds(rb->legalIntents(), rb->engineState());
                state.ApplyAction(ids.front());
                continue;
            }
            return;
        }
    }

    /// The legal actions (ascending), keeping only the first of each group of
    /// identical options: options the decider sees exactly the same way
    /// (openspiel::visibleDescription — same card, place, Might, damage,
    /// statuses, buffs, keywords, gear; never an object id), such as two
    /// copies of a unit in the same state. Such options share an action slot
    /// (they are "twins"), so only options sharing a slot are compared.
    std::vector<::open_spiel::Action> distinctActions(const ::open_spiel::State& state) const {
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        if (!merge_twins_ || !rb || state.IsTerminal()) return state.LegalActions();
        // The action ids, computed once (LegalActions() would compute them
        // again): the sorted legal list is built from them here, as
        // RiftboundState::LegalActions does.
        const std::vector<Intent>& intents = rb->legalIntents();
        const GameState& g = rb->engineState();
        const std::vector<int> ids = openspiel::actionIds(intents, g);
        std::vector<::open_spiel::Action> legal;
        legal.reserve(ids.size());
        for (int id : ids) {
            if (id == openspiel::kNoActionId) return state.LegalActions();   // it reports the error
            legal.push_back(static_cast<::open_spiel::Action>(id));
        }
        std::sort(legal.begin(), legal.end());
        legal.erase(std::unique(legal.begin(), legal.end()), legal.end());
        if (legal.size() < 2) return legal;

        std::map<int, std::vector<size_t>> by_slot;   // slot -> indices into intents
        bool shared = false;
        for (size_t j = 0; j < ids.size(); ++j) {
            auto& members = by_slot[openspiel::actionIdSlot(ids[j])];
            members.push_back(j);
            shared = shared || members.size() > 1;
        }
        if (!shared) return legal;   // no two options share a slot: no twins

        std::set<::open_spiel::Action> drop;
        for (const auto& [slot, members] : by_slot) {
            if (members.size() < 2) continue;
            std::vector<std::vector<int64_t>> desc;
            desc.reserve(members.size());
            for (size_t j : members) desc.push_back(openspiel::visibleDescription(intents[j], g));
            for (size_t a = 0; a < members.size(); ++a) {
                if (drop.count(ids[members[a]])) continue;
                for (size_t b = 0; b < members.size(); ++b) {
                    if (a == b || ids[members[a]] == ids[members[b]]) continue;
                    if (desc[a] == desc[b] && ids[members[a]] < ids[members[b]])
                        drop.insert(ids[members[b]]);
                }
            }
        }
        if (drop.empty()) return legal;
        std::vector<::open_spiel::Action> out;
        out.reserve(legal.size() - drop.size());
        for (auto a : legal) if (!drop.count(a)) out.push_back(a);
        return out;
    }

    std::mt19937_64 rng_;
    std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator_;
    double uct_c_;
    int max_simulations_;
    bool root_player_keys_;
    bool skip_unbranched_ = true;
    bool settle_leaves_ = false;
    bool settle_past_turn_ = false;
    bool deepen_to_turn_end_ = false;
    int root_turn_ = -1;
    int deepen_steps_ = 0;
    static constexpr int kMaxDeepenSteps = 30;

    static int turnOf(const ::open_spiel::State& state) {
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        return rb ? rb->engineState().turn.turn_number : -1;
    }
    bool merge_twins_ = true;
    double best_reply_weight_ = 0.0;
    static constexpr int kBestReplyMinVisits = 5;
    ::open_spiel::Player root_player_ = 0;
    std::map<Key, Node> nodes_;
    std::map<int, Child> root_;   // by index into the live legal list
    std::map<int, double> root_prior_;   // PUCT priors of the root, by live index
    std::shared_ptr<PolicyNet> policy_;
    double puct_c_ = 1.5;
    std::vector<float> policy_features_;

    // ── Tree recording (setRecordTree / dumpTree) ──
    // Root options are keyed by live index, other nodes' by action id.
    struct NodeInfo {
        std::string header;                                  // "P1 MainPhase: ..."
        std::map<::open_spiel::Action, std::string> labels;  // option words
    };
    struct Edge {
        std::map<Key, int> next;                  // the node reached, how often
        std::map<std::string, int> auto_played;   // decisions played through on the way
    };
    inline static const Key kRootKey{-100, "root"};
    inline static const Key kTerminalKey{-200, "game over"};
    const CardDB* record_db_ = nullptr;
    std::map<Key, NodeInfo> info_;
    std::map<std::pair<Key, ::open_spiel::Action>, Edge> edges_;
    std::pair<Key, ::open_spiel::Action> pending_edge_{kRootKey, -1};

    static PlayerId seatOf(::open_spiel::Player p) {
        return p == 0 ? PlayerId::Player1 : PlayerId::Player2;
    }
    static std::string headerOf(const openspiel::RiftboundState& rb) {
        const ::open_spiel::Player p = rb.CurrentPlayer();
        std::string h = "P" + std::to_string(p + 1) + " " + toString(rb.decisionPrompt().kind);
        const std::string& q = rb.decisionPrompt().question;
        if (!q.empty()) h += ": " + q;
        return h;
    }
    void recordNode(const Key& key, const ::open_spiel::State& state,
                    const std::vector<::open_spiel::Action>& legal) {
        const auto* rb = dynamic_cast<const openspiel::RiftboundState*>(&state);
        if (!rb) return;
        NodeInfo& info = info_[key];
        if (info.header.empty()) info.header = headerOf(*rb);
        bool missing = false;
        for (auto a : legal) if (!info.labels.count(a)) { missing = true; break; }
        if (!missing) return;
        const PromptDescription d = describePrompt(rb->engineState(), rb->decisionPrompt(),
                                                   rb->legalIntents(), seatOf(state.CurrentPlayer()),
                                                   *record_db_);
        for (const auto& opt : d.options)
            if (!info.labels.count(opt.action_id)) info.labels[opt.action_id] = opt.text;
    }
    void recordEdge(const ::open_spiel::State& state, const std::map<std::string, int>& auto_played) {
        if (pending_edge_.second < 0) return;
        Edge& e = edges_[pending_edge_];
        ++e.next[state.IsTerminal() ? kTerminalKey : keyOf(state)];
        for (const auto& [kind, n] : auto_played) e.auto_played[kind] += n;
        pending_edge_.second = -1;
    }

    static int totalVisits(const std::map<int, Child>& m) {
        int t = 0;
        for (const auto& [i, c] : m) t += c.visits;
        return t;
    }
    std::string describe(const Key& key) const {
        if (key == kTerminalKey) return "(game over)";
        auto it = info_.find(key);
        return it == info_.end() ? "?" : it->second.header;
    }
    std::string labelOf(const Key& key, ::open_spiel::Action a) const {
        auto it = info_.find(key);
        if (it != info_.end()) {
            auto l = it->second.labels.find(a);
            if (l != it->second.labels.end() && !l->second.empty()) return l->second;
        }
        return "action " + std::to_string(a);
    }
    template <class Children>
    void printChildren(std::ostringstream& o, const Key& key, const Children& children, int depth,
                       int max_depth, int min_visits, const std::string& indent) const {
        std::vector<std::pair<::open_spiel::Action, Child>> sorted(children.begin(), children.end());
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const auto& a, const auto& b) { return a.second.visits > b.second.visits; });
        int hidden = 0;
        for (const auto& [a, c] : sorted) {
            if (c.visits < min_visits) { ++hidden; continue; }
            char val[32];
            std::snprintf(val, sizeof val, "%+.3f", c.visits ? c.return_sum / c.visits : 0.0);
            o << indent << "- " << labelOf(key, a) << "   [" << c.visits << " visits, value "
              << val << "]\n";
            auto e = edges_.find({key, a});
            if (e == edges_.end()) continue;
            if (!e->second.auto_played.empty()) {
                o << indent << "    (played through:";
                for (const auto& [kind, n] : e->second.auto_played) o << " " << n << "x " << kind;
                o << ")\n";
            }
            if (depth >= max_depth) continue;
            int reached = 0;
            for (const auto& [k, n] : e->second.next) reached += n;
            for (const auto& [next, n] : e->second.next) {
                o << indent << "    > " << describe(next);
                if (e->second.next.size() > 1) o << "  (" << n << " of " << reached << " sims)";
                auto node = nodes_.find(next);
                const bool leaf = next != kTerminalKey &&
                                  (node == nodes_.end() || node->second.children.empty());
                if (leaf) o << "  (leaf: scored here)";
                o << "\n";
                if (!leaf && next != kTerminalKey)
                    printChildren(o, next, node->second.children, depth + 1, max_depth, min_visits,
                                  indent + "      ");
            }
        }
        if (hidden) o << indent << "- (" << hidden << " more with < " << min_visits << " visits)\n";
    }
};

} // namespace

// ─── IsMctsAgent ───────────────────────────────────────────────────────────

struct IsMctsAgent::Impl {
    std::shared_ptr<const ::open_spiel::Game> game;
    std::unique_ptr<IsMctsSearch> search;
    int sims;
    WorldModel world_model;
    std::unique_ptr<LiveMirror> mirror;
    std::unique_ptr<WorldSampler> sampler;   // Sampled only
    SearchSummary last;
    bool check_worlds = false;
    long worlds_checked = 0;

    Impl(std::string d1, std::string d2,
         uint64_t engine_seed, uint64_t mcts_seed, int sim_count, WorldModel model,
         MatchFormat format)
        : sims(sim_count), world_model(model) {
        game = ::open_spiel::LoadGame(buildGameStr(d1, d2, engine_seed, format));
        if (!game) {
            throw std::runtime_error(
                "IsMctsAgent: LoadGame('riftbound') returned null — "
                "check deck paths and OpenSpiel registration.");
        }
        mirror = std::make_unique<LiveMirror>(game, engine_seed,
                                              mcts_seed ^ 0xC3C3C3C3u);
        search = std::make_unique<IsMctsSearch>(
            /*seed=*/mcts_seed ^ 0x3C3C3C3Cu,
            std::make_shared<RiftboundHeuristicEvaluator>(),
            /*uct_c=*/2.0,
            /*max_simulations=*/sims,
            /*root_player_keys=*/model == WorldModel::Sampled);
        if (world_model == WorldModel::Sampled) {
            sampler = std::make_unique<WorldSampler>(
                static_cast<const openspiel::RiftboundGame&>(*game).cardDb());
        }
        const char* env = std::getenv("RIFTBOUND_ISMCTS_CHECK_WORLDS");
        check_worlds = env && *env && std::string(env) != "0";
    }

    /// One simulation's world at the decision `root` is in, for `observer`.
    std::unique_ptr<openspiel::RiftboundState> makeWorld(
        const openspiel::RiftboundState& root, PlayerId observer) {
        std::unique_ptr<openspiel::RiftboundState> world(
            static_cast<openspiel::RiftboundState*>(root.Clone().release()));
        if (world_model == WorldModel::Perfect) return world;
        std::mt19937_64& rng = search->rng();
        const uint64_t draw_seed = rng();
        const uint64_t engine_rng_seed = rng();
        world->editHiddenInformation(
            [&](GameState& g) {
                std::mt19937_64 draw(draw_seed);
                sampler->sample(g, observer, draw);
            },
            engine_rng_seed);
        if (check_worlds) {
            const auto problems = sampler->check(root.engineState(), world->engineState(), observer);
            ++worlds_checked;
            if (!problems.empty()) {
                std::string all;
                for (const auto& p : problems) all += "\n  " + p;
                throw std::logic_error("IsMctsAgent: a sampled world contradicts what " +
                                       std::string(toString(observer)) + " knows:" + all);
            }
        }
        return world;
    }
};

IsMctsAgent::IsMctsAgent(std::string deck1_path,
                         std::string deck2_path,
                         std::string /*registry_path*/,
                         uint64_t    engine_seed,
                         uint64_t    mcts_seed,
                         int         sims,
                         WorldModel  world,
                         MatchFormat format)
    : impl_(std::make_unique<Impl>(std::move(deck1_path),
                                   std::move(deck2_path),
                                   engine_seed, mcts_seed, sims, world, format)) {}

IsMctsAgent::~IsMctsAgent() = default;

const SearchSummary& IsMctsAgent::lastSearch() const { return impl_->last; }
void IsMctsAgent::setCheckWorlds(bool on) { impl_->check_worlds = on; }
long IsMctsAgent::worldsChecked() const { return impl_->worlds_checked; }
void IsMctsAgent::setSearchEveryDecision(bool on) { impl_->search->setSkipUnbranched(!on); }
void IsMctsAgent::setKnowsOpponentDecklist(bool on) {
    if (!impl_->sampler) return;   // WorldModel::Perfect sees everything anyway
    if (!on) {
        impl_->sampler = std::make_unique<WorldSampler>(
            static_cast<const openspiel::RiftboundGame&>(*impl_->game).cardDb());
        return;
    }
    // Both decklists, read off a new game of the same decks: every card a
    // player starts with is an object they own (the agent is told its seat
    // only per decision, so both lists are given; the sampler uses the
    // opponent's).
    std::unique_ptr<::open_spiel::State> fresh = impl_->game->NewInitialState();
    const auto& g = static_cast<const openspiel::RiftboundState&>(*fresh).engineState();
    for (PlayerId p : {PlayerId::Player1, PlayerId::Player2}) {
        std::vector<CardDefId> main_deck, runes;
        for (const auto& [id, o] : g.objects) {
            if (o.owner != p || o.isToken()) continue;
            if (o.card_type == CardType::Rune) runes.push_back(o.card_def_id);
            else if (o.card_type != CardType::Battlefield && o.card_type != CardType::Legend)
                main_deck.push_back(o.card_def_id);
        }
        impl_->sampler->setKnownDecklist(p, std::move(main_deck), std::move(runes));
    }
}

void IsMctsAgent::setRecordTree(bool on) {
    impl_->search->setRecordTree(
        on ? &static_cast<const openspiel::RiftboundGame&>(*impl_->game).cardDb() : nullptr);
}

std::string IsMctsAgent::lastTree(int max_depth, int min_visits) const {
    return impl_->search->dumpTree(max_depth, min_visits);
}

void IsMctsAgent::setMergeTwins(bool on) { impl_->search->setMergeTwins(on); }

void IsMctsAgent::setExploration(double c) { impl_->search->setExploration(c); }
void IsMctsAgent::setPolicyNet(const std::string& path, double puct_c) {
    impl_->search->setPolicy(std::make_shared<PolicyNet>(PolicyNet::load(path)), puct_c);
}

void IsMctsAgent::setSettlePastTurn(bool on) { impl_->search->setSettlePastTurn(on); }

void IsMctsAgent::setDeepenToTurnEnd(bool on) { impl_->search->setDeepenToTurnEnd(on); }

void IsMctsAgent::setBestReplyWeight(double w) { impl_->search->setBestReplyWeight(w); }

void IsMctsAgent::setNetEvaluator(const std::string& path, bool settle_leaves, double net_weight,
                                  double hand_weight, double squash) {
    auto e = std::make_shared<RiftboundNetEvaluator>(RiftboundNetEvaluator::load(path));
    if (net_weight >= 0 && net_weight < 1) {
        auto score = std::make_shared<RiftboundWeightedEvaluator>();
        if (hand_weight >= 0) score->hand_weight = hand_weight;
        if (squash > 0) score->squash = squash;
        e->blendWith(score, net_weight);
    }
    impl_->search->setEvaluator(e);
    impl_->search->setSettleLeaves(settle_leaves);
}

void IsMctsAgent::setWeightedEvaluator(bool settle_leaves, double hand_weight, double squash) {
    auto e = std::make_shared<RiftboundWeightedEvaluator>();
    if (hand_weight >= 0) e->hand_weight = hand_weight;
    if (squash > 0) e->squash = squash;
    impl_->search->setEvaluator(e);
    impl_->search->setSettleLeaves(settle_leaves);
}

Intent IsMctsAgent::selectAction(const GameState& state,
                                 const std::vector<Intent>& legal_actions) {
    impl_->last = SearchSummary{};
    if (legal_actions.empty()) {
        return Intent::concede(decidingPlayer(state, legal_actions));
    }
    auto unsearched = [&]() -> Intent {
        const Intent& pick = impl_->mirror->unsearched(legal_actions);
        impl_->last.chosen = static_cast<int>(&pick - legal_actions.data());
        return pick;
    };
    // The mirror is kept in step at every decision, searched or not.
    const openspiel::RiftboundState* os_state =
        impl_->mirror->rootFor(state, legal_actions);
    if (legal_actions.size() == 1) {
        impl_->last.chosen = 0;
        return legal_actions.front();
    }
    // Which rune pays: the engine's first option, unsearched (setSearchEveryDecision).
    if (impl_->search->skipsUnbranched() && os_state && !os_state->IsTerminal() &&
        isRunePayment(os_state->decisionPrompt())) {
        const Intent& first = os_state->legalIntents().front();
        for (size_t i = 0; i < legal_actions.size(); ++i) {
            if (legal_actions[i] == first) {
                impl_->last.chosen = static_cast<int>(i);
                return legal_actions[i];
            }
        }
        impl_->last.chosen = 0;
        return legal_actions.front();
    }
    // The setup battlefield choice (see the class comment).
    if (state.battlefields.empty()) return unsearched();
    if (!os_state || os_state->IsTerminal()) return unsearched();

    const PlayerId observer = decidingPlayer(state, legal_actions);
    impl_->last = impl_->search->step(
        [&]() { return impl_->makeWorld(*os_state, observer); }, legal_actions);
    return legal_actions[impl_->last.chosen];
}

} // namespace riftbound
