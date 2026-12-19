// Live mirror add-on for CR-Kata-v2. Includes the author's unchanged engine file and adds functions that move a
// simulated battle onto the state read from a live match. No file, network or process access.
#include <cmath>
#include "battle_world.cpp"
#include "kata_live.hpp"

namespace crsim {

// The engine's own permanent context (units keep pointers into it, so a temporary one must not be used). bind_ctx is
// private; naming a private member in an explicit template instantiation is allowed, so the author's file stays unchanged.
BattleStepContext& kata_ctx(const BattleEngine&, BattleState&);
template <auto M> struct KataBind {
    friend BattleStepContext& kata_ctx(const BattleEngine& e, BattleState& s) { return (e.*M)(s); }
};
template struct KataBind<&BattleEngine::bind_ctx>;

static bool kata_body(const CharacterSlot& c) { return c.in_use && c.alive && !c.is_tower; }

void kata_sync_world(const BattleEngine& eng, BattleState& st, KataUnit* u, int n, const KataTower* t, int nt,
                     const int32_t* king_awake, int32_t* out) {
    BattleStepContext* ctx = &kata_ctx(eng, st);
    bool taken[BW_MAX_CHARACTERS]{};
    auto slot_of = [&](int32_t id) -> int {
        for (int i = 0; i < st.holder.live_count; ++i)
            if (st.holder.live[i].kind == KIND_CHARACTER && st.holder.live[i].id == id) return st.holder.live[i].slot;
        return -1;
    };
    int slots[256];
    n = std::min(n, 256);
    for (int i = 0; i < n; ++i) {
        const int s = u[i].sim_id > 0 ? slot_of(u[i].sim_id) : -1;
        slots[i] = -1;
        if (s >= 0 && kata_body(st.characters[s]) && !taken[s] && (st.characters[s].side & 1) == u[i].side
            && st.characters[s].unit_id == u[i].unit_row) { slots[i] = s; taken[s] = true; }
    }
    for (int i = 0; i < n; ++i) {                      // nearest free unit of the same kind and side
        if (slots[i] >= 0) continue;
        int64_t best = int64_t(6000) * 6000 + 1;
        for (int k = 0; k < st.holder.live_count; ++k) {
            const EntityRef& er = st.holder.live[k];
            if (er.kind != KIND_CHARACTER || taken[er.slot]) continue;
            const CharacterSlot& c = st.characters[er.slot];
            if (!kata_body(c) || (c.side & 1) != u[i].side || c.unit_id != u[i].unit_row) continue;
            const int64_t dx = c.x - u[i].x, dy = c.y - u[i].y, d = dx * dx + dy * dy;
            if (d < best) { best = d; slots[i] = er.slot; }
        }
        if (slots[i] >= 0) taken[slots[i]] = true;
    }
    for (int k = st.holder.live_count - 1; k >= 0; --k) {   // gone from the live board: take it off without a death
        if (k >= st.holder.live_count) continue;
        const EntityRef er = st.holder.live[k];
        if (er.kind != KIND_CHARACTER || taken[er.slot]) continue;
        const CharacterSlot& c = st.characters[er.slot];
        if (!kata_body(c) || c.attached || c.parent_id > 0) continue;
        if (c.state == GridEntityState::DEPLOYING || c.state == GridEntityState::WAITING_TO_DEPLOY
            || c.state == GridEntityState::SPAWN_PATHFIND) continue;
        if (!c.has_hit_points) continue;
        ctx->clearing_remove_at(k);
        ++out[2];
    }
    for (int i = 0; i < n; ++i) {
        KataUnit& v = u[i];
        if (slots[i] < 0) {
            const int16_t s = ctx->create_character(v.unit_row, v.side, v.x, v.y, 11, -1, -1, v.deploy_ms <= 0);
            if (s < 0) { v.sim_id = -1; ++out[3]; continue; }
            st.characters[s].deploy_index = v.deploy_index;
            st.characters[s].cast_id = v.deploy_index;
            ctx->holder_add(KIND_CHARACTER, s);
            ctx->start_character(s);
            slots[i] = s;
            ++out[1];
        } else ++out[0];
        CharacterSlot& c = st.characters[slots[i]];
        v.sim_id = c.id;
        if (!c.attached) {
            const int64_t dx = c.x - v.x, dy = c.y - v.y;
            out[4] = std::max(out[4], int32_t(std::sqrt(double(dx * dx + dy * dy))));
            if (dx * dx + dy * dy > 150 * 150) { c.x = c.prev_x = v.x; c.y = c.prev_y = v.y; }
        }
        if (c.has_hit_points && v.hp_ppm >= 0)
            c.hp.hit_points = std::max(1, int32_t(int64_t(c.hp.maximum) * v.hp_ppm / 1000000));
        if (c.has_hit_points && v.shield_ppm >= 0 && c.hp.shield_maximum > 0)
            c.hp.shield = int32_t(int64_t(c.hp.shield_maximum) * v.shield_ppm / 1000000);
        if (c.state == GridEntityState::DEPLOYING && v.deploy_ms >= 0) c.deploy_countdown = std::max(1, v.deploy_ms);
        ctx->sync_slot_to_views(int16_t(slots[i]));
    }
    ctx->holder_cleanup();
    for (int k = 0; k < st.holder.live_count; ++k) {
        const EntityRef er = st.holder.live[k];
        if (er.kind != KIND_CHARACTER || !st.characters[er.slot].is_tower) continue;
        CharacterSlot& c = st.characters[er.slot];
        const bool king = st.king_slot[c.side & 1] == er.slot;
        for (int i = 0; i < nt; ++i) {
            if (t[i].side != (c.side & 1) || bool(t[i].king) != king || (!king && (t[i].x < 9000) != (c.x < 9000))) continue;
            if (t[i].hp_ppm > 0) {
                c.hp.hit_points = std::max(1, int32_t(int64_t(c.hp.maximum) * t[i].hp_ppm / 1000000));
                if (king && king_awake[c.side & 1] && (c.flags & eng.entity_flags().inactive)) {
                    QueuedHit& q = st.hit_queue.hits[st.hit_queue.hit_count++];   // 1 damage wakes it as in a match
                    q = QueuedHit{}; q.kind = QueuedHitKind::DIRECT; q.target_id = c.id; q.amount = 1;
                    q.source_side = 1 - (c.side & 1);
                }
            } else if (c.alive && !king) ctx->queue_kill(c.id, INVALID_ENTITY_ID, QueuedHitKind::KILL);
            ctx->sync_slot_to_views(er.slot);
        }
    }
}

} // namespace crsim
