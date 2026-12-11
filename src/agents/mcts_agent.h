#pragma once
/// @file mcts_agent.h
/// AgentInterface adapters for search: OpenSpiel's MCTSBot, and an information-set
/// MCTS (the ISMCTSBot algorithm, see IsMctsSearch in mcts_agent.cpp).
///
/// `MctsAgent` is perfect-information search (it sees hidden cards);
/// `IsMctsAgent` is honest by default: it searches worlds drawn from what its
/// player knows (determinizer.h). Both need the mirror described here — the
/// honest one only as the position its worlds are drawn from.
///
/// MCTS works on a clone-able `open_spiel::State` that wraps the
/// engine. The agent keeps one such state as a mirror of the game it is
/// playing in: at each `selectAction` it replays the choices the live
/// game has made since the agent's previous decision
/// (`GameState::action_history`, one exact token per decision) onto the
/// mirror, then searches from it. The mirror is built from the same
/// decks and engine seed, so it is the live position exactly — RNG stream
/// included — at every kind of decision, mid-chain and mid-combat too.
///
/// If the history cannot reproduce the live state (wrong `engine_seed`,
/// or `StateEditor` god-mode edits, which bypass the engine and its
/// history), the agent falls back to resuming a copy of the live
/// GameState. That works only at top-level main-phase decisions, and the
/// copy's future shuffles are not the live game's; any other decision is
/// then answered with a uniformly random legal action instead of a search.
///
/// The agent is single-threaded internally. Two instances in the same
/// game are independent: each owns its mirror and its search tree.
///
/// Wiring: see `buildAgent` in `src/main.cpp` (`mcts:sims=N`).

#include "agent_interface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace riftbound {

/// Perfect-information MCTS: searches in exact copies of the live game, so it
/// sees the opponent's hand, both deck orders and every future shuffle. A
/// benchmark rung only, never a teacher (it would teach acting on cards a
/// player cannot see); the honest search is IsMctsAgent.
class MctsAgent : public AgentInterface {
public:
    /// `deck1_path` / `deck2_path` MUST match the decks of the engine
    /// running this game. `registry_path` is ignored (card data is
    /// compiled in); the parameter is kept for source compatibility.
    /// `engine_seed` MUST equal the seed passed to GameEngine::runGame
    /// for this game: the mirror replays the live game's choices on an
    /// engine seeded with it. With a different seed the replay does not
    /// reproduce the live state; the agent detects that and degrades as
    /// described above rather than planning in a phantom game.
    /// `mcts_seed` drives MCTSBot's internal exploration RNG — it
    /// affects tiebreak order in the search tree but not the game
    /// state. Distinct per-seat so two MctsAgent instances in the
    /// same game explore independent trees.
    /// `sims` is the MCTSBot simulation budget per decision.
    MctsAgent(std::string deck1_path,
              std::string deck2_path,
              std::string registry_path,
              uint64_t    engine_seed,
              uint64_t    mcts_seed,
              int         sims,
              MatchFormat format = MatchFormat::BestOf1);
    ~MctsAgent() override;

    MctsAgent(const MctsAgent&) = delete;
    MctsAgent& operator=(const MctsAgent&) = delete;

    Intent selectAction(
        const GameState& state,
        const std::vector<Intent>& legal_actions
    ) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// What the last search of an `IsMctsAgent` found at its root, per option of
/// the live decision. For a recorder: the visit distribution is the search's
/// policy (a teacher's target), `root_value` its estimate of the position.
struct SearchSummary {
    /// False when the decision was answered without a search (one option, the
    /// setup battlefield choice, or no position to search from); the vectors
    /// are then empty and `chosen` is still the index answered.
    bool searched = false;
    /// Index into the live legal list of the option played.
    int chosen = -1;
    /// Per live legal index: root visits, and the mean return of the deciding
    /// player over them (0 where unvisited).
    std::vector<int> visits;
    std::vector<double> value;
    /// Visit-weighted mean return of the deciding player at the root.
    double root_value = 0.0;
    int simulations = 0;
};

/// Information-set MCTS — same wiring shape as MctsAgent. The search is the
/// algorithm of OpenSpiel's `ISMCTSBot` (UCT, one world per simulation, tree
/// nodes keyed by what the player to move observes), implemented in
/// mcts_agent.cpp with ordered containers so that a game is a function of its
/// seeds (`IsMctsSearch`).
///
/// **Honest by default** (`WorldModel::Sampled`): each simulation runs in a
/// world drawn by `WorldSampler` (determinizer.h) from what the deciding
/// player knows — the opponent's hand, facedown cards and deck drawn from a
/// model of a legal deck around their legend, both deck orders shuffled except
/// the slots the player knows, the engine's RNG reseeded. The search never
/// reads a card the player cannot see: two live games that differ only in
/// such cards give the same search (IsMctsHonestTest). It still needs both
/// deck lists and the engine seed, as MctsAgent does, to keep a mirror of the
/// live game that the worlds are drawn from — only the drawing is honest.
///
/// `WorldModel::Perfect` searches in copies of the real game instead: it sees
/// the opponent's hand and both deck orders. A benchmark rung only, never a
/// teacher.
///
/// The move played is the most visited root option (ties broken by the
/// agent's RNG); `lastSearch()` gives the whole root.
///
/// Decisions not searched: the setup battlefield choice of a Match (CR 488.5;
/// the opponent's pick is held by the engine's suspended call, which a world
/// cannot redraw — item L3) is answered uniformly from the agent's RNG. A
/// Duel (the default, CR 487.5) has no such decision. `format` must be the
/// live game's Mode of Play: the mirror plays the same setup.
class IsMctsAgent : public AgentInterface {
public:
    enum class WorldModel { Sampled, Perfect };

    IsMctsAgent(std::string deck1_path,
                std::string deck2_path,
                std::string registry_path,
                uint64_t    engine_seed,
                uint64_t    mcts_seed,
                int         sims,
                WorldModel  world = WorldModel::Sampled,
                MatchFormat format = MatchFormat::BestOf1);
    ~IsMctsAgent() override;

    IsMctsAgent(const IsMctsAgent&) = delete;
    IsMctsAgent& operator=(const IsMctsAgent&) = delete;

    Intent selectAction(
        const GameState& state,
        const std::vector<Intent>& legal_actions
    ) override;

    /// The root of the search behind the last answer (see SearchSummary).
    const SearchSummary& lastSearch() const;

    /// Check every sampled world against the searcher's knowledge
    /// (WorldSampler::check) and throw std::logic_error on a disagreement.
    /// Off by default (costs a second pass per simulation); also switched on
    /// by the environment variable RIFTBOUND_ISMCTS_CHECK_WORLDS=1.
    void setCheckWorlds(bool on);
    /// Worlds checked so far.
    long worldsChecked() const;

    /// Search every decision, as before the skip below existed (for
    /// comparison). Default off: decisions with one option, and which rune
    /// pays (PromptKind::RuneForEnergy / RuneForPower), are answered without
    /// searching — live with the engine's first option, and inside a
    /// simulation without a tree node — so the tree's depth goes to decisions
    /// that matter.
    void setSearchEveryDecision(bool on);

    /// Score leaves with RiftboundWeightedEvaluator (Might, points, hand and
    /// runes, each as a difference) instead of the score-only heuristic.
    /// `settle_leaves`: first play a leaf in mid-chain / showdown / combat
    /// forward, both players passing, until it is quiet. `hand_weight`: the
    /// score of a card in hand (default 0.05); `squash`: the weighted sum is
    /// divided by it before tanh (default 1; above 1 is a gentler curve).
    /// Negative: the default.
    void setWeightedEvaluator(bool settle_leaves, double hand_weight = -1, double squash = -1);

    /// Score leaves with a value network trained on self-play (an RBVN file
    /// from python/rbsolver/export_value.py; loaded once per path and shared),
    /// settling them first like the weighted score. Throws if the file is
    /// missing or does not match the engine's feature vector. `net_weight`
    /// in [0, 1): blend net_weight * net + (1 - net_weight) * the weighted
    /// score (with `hand_weight` / `squash` as in setWeightedEvaluator);
    /// otherwise the net alone.
    void setNetEvaluator(const std::string& path, bool settle_leaves = true,
                         double net_weight = 1.0, double hand_weight = -1, double squash = -1);

    /// Let the search know the opponent's decklist (open-decklist play): the
    /// opponent's unseen cards are drawn from their list minus what has been
    /// seen, instead of from every card their legend allows. Still honest
    /// about which card is where (WorldSampler::setKnownDecklist).
    void setKnowsOpponentDecklist(bool on);

    /// Search only one of each group of identical options (two copies of a
    /// card in the same state: the same choice to the decider, by
    /// openspiel::visibleDescription). On by default; off searches each copy
    /// separately, as before.
    void setMergeTwins(bool on);

    /// The exploration constant of the search's tree policy (UCT's c; default
    /// 2.0, values in [-1, 1]). Lower: fewer visits to options that look
    /// worse, so a node's average sits closer to its best option's value.
    void setExploration(double c);

    /// Guide the search with a trained policy net (an RBPN file, loaded once
    /// per path): PUCT, an option's score Q + puct_c * P * sqrt(N) / (1 + n)
    /// with P the net's prior, instead of UCB1. Replaces setExploration's c.
    void setPolicyNet(const std::string& path, double puct_c = 1.5);

    /// With the weighted evaluator's settling: a leaf still in the turn the
    /// search started in is played past the end of that turn (nothing more
    /// done, the turn ended, the next turn's draw and channel) before it is
    /// scored. Off by default.
    void setSettlePastTurn(bool on);

    /// A simulation still in the turn the search started in keeps adding tree
    /// nodes until that turn is over (at most 30), instead of stopping at its
    /// first new node. Off by default.
    void setDeepenToTurnEnd(bool on);

    /// Blend weight w in [0, 1] of the best-reply value (default 0: plain
    /// averaging). Each node passes up (1 - w) * the simulation's return +
    /// w * the value of the decider's best option there, each option counted
    /// with how often it was available (an option it always has, like pass,
    /// caps the chain): an opponent who has an option is assumed to take it.
    void setBestReplyWeight(double w);

    /// Debugging: record each search's tree (slower; off by default) so that
    /// lastTree() can print it — the options, visits and values of every
    /// node, and what was played through between them. Nothing is written
    /// anywhere: the caller prints the text.
    void setRecordTree(bool on);
    std::string lastTree(int max_depth, int min_visits) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace riftbound
