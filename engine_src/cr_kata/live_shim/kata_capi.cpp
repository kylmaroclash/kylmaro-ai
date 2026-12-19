// Live mirror add-on: C functions on the author's unchanged interface file.
#include "sim_capi_v2.cpp"
#include "kata_live.hpp"

extern "C" {
CRSIM_V2_API int32_t crsim_v2_kata_unit_row(const CrSimV2Tables* t, const char* name) {
    auto it = t->tables.unit_by_name.find(name);
    return it == t->tables.unit_by_name.end() ? -1 : it->second;
}
CRSIM_V2_API int32_t crsim_v2_kata_tick(const CrSimV2Battle* b) { return b->state.tick; }
CRSIM_V2_API int32_t crsim_v2_kata_ended(const CrSimV2Battle* b) { return b->have_terminal || b->state.match.ended; }

// A card seen on the live board. form: 0 normal, 1 evo, 2 hero. spare: deck place to reuse when the card is new.
// Returns the deployment index it will get, or a negative error.
CRSIM_V2_API int32_t crsim_v2_kata_play(CrSimV2Battle* b, int32_t side, int32_t v2, int32_t form, int32_t x, int32_t y,
                                       int32_t spare) {
    if (side < 0 || side > 1 || v2 < 1 || v2 > CRSIM_V2_N_BASE_CARDS || spare < 0 || spare >= MAX_DECK_SIZE) return -1;
    std::lock_guard<std::mutex> lock(b->api_mutex);
    auto& ms = b->state.match.sides[side];
    const int32_t row = b->tables->v2_card_to_table_card[v2];
    if (row < 0) return -2;
    int32_t i = b->state.match.deck_index(side, row);
    if (i < 0) { i = spare; ms.deck[i] = b->engine->match_card(row); }
    if (form == 1 && b->tables->v2_base_to_evo[v2] > 0) {
        ms.slot_flags[i] = SLOT_FLAG_EVOLUTION;
        ms.evolution_counts[i] = ms.deck[i].form_row(MatchCard::EVO_FORM).dark_elixir_cost;
    } else if (form == 2 && b->tables->v2_base_to_hero[v2] > 0) ms.slot_flags[i] = SLOT_FLAG_HERO;
    else if (ms.slot_flags[i] & SLOT_FLAG_EVOLUTION) ms.evolution_counts[i] = 0;
    const int32_t h = ms.hand.slot_of(i);
    if (h < 0 || h >= HAND_SLOTS) ms.hand.slots[0] = i;
    ms.elixir = 10 * ELIXIR_SCALE;
    const int32_t now = b->state.tick;
    if (!b->engine->queue_play(b->state, now, now, side, row, 11, x, y)) return -3;
    return ms.deploy_counter;
}

// Our seat: the real elixir and hand (v2 base ids, 0 = empty), next card first in the queue, evo ready flags per hand slot.
CRSIM_V2_API int32_t crsim_v2_kata_private(CrSimV2Battle* b, int32_t side, int32_t elixir, const int32_t* hand4,
                                          const int32_t* evo4, const int32_t* queue, int32_t queue_n) {
    if (side < 0 || side > 1 || queue_n < 0 || queue_n > MAX_DECK_SIZE) return -1;
    std::lock_guard<std::mutex> lock(b->api_mutex);
    auto& ms = b->state.match.sides[side];
    auto index = [&](int32_t v2) {
        return v2 > 0 && v2 <= CRSIM_V2_N_BASE_CARDS ? b->state.match.deck_index(side, b->tables->v2_card_to_table_card[v2]) : -1;
    };
    for (int i = 0; i < HAND_SLOTS; ++i) {
        const int32_t d = index(hand4[i]);
        if (hand4[i] && d < 0) return -2;
        ms.hand.slots[i] = hand4[i] ? d : HAND_EMPTY;
        if (d >= 0 && (ms.slot_flags[d] & SLOT_FLAG_EVOLUTION)) {
            const int32_t need = ms.deck[d].form_row(MatchCard::EVO_FORM).dark_elixir_cost;
            if (evo4[i]) ms.evolution_counts[d] = need;
            else if (ms.evolution_counts[d] >= need) ms.evolution_counts[d] = std::max(0, need - 1);
        }
    }
    int32_t n = 0;
    for (int i = 0; i < queue_n; ++i) { const int32_t d = index(queue[i]); if (d >= 0) ms.hand.queue[n++] = d; }
    ms.hand.queue_size = n;
    ms.elixir = std::max(0, std::min(10 * ELIXIR_SCALE, elixir));
    return 0;
}

CRSIM_V2_API int32_t crsim_v2_kata_sync(CrSimV2Battle* b, KataUnit* u, int32_t n, const KataTower* t, int32_t nt,
                                       const int32_t* king_awake2, int32_t* out5) {
    std::lock_guard<std::mutex> lock(b->api_mutex);
    for (int i = 0; i < 5; ++i) out5[i] = 0;
    if (b->have_terminal) return 1;
    for (int i = 0; i < n; ++i)
        if (u[i].side < 0 || u[i].side > 1 || u[i].unit_row < 0 || size_t(u[i].unit_row) >= b->tables->tables.units.size()) return -1;
    kata_sync_world(*b->engine, b->state, u, n, t, nt, king_awake2, out5);
    b->row.history.observe(*b->tables, b->state);      // which card each unit came from, as after a step
    b->row.mask_cache.clear();
    return 0;
}

// Steps between two live frames: towers cannot fall in the mirror, only when the live match says so.
CRSIM_V2_API int32_t crsim_v2_kata_step(CrSimV2Battle* b, int32_t ticks) {
    for (int32_t i = 0; i < b->state.holder.live_count; ++i) {
        const auto& er = b->state.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        auto& c = b->state.characters[er.slot];
        if (c.is_tower && c.alive && c.hp.hit_points > 0) c.hp.hit_points = c.hp.maximum;
    }
    return crsim_v2_battle_step(b, ticks);
}

// Our card left the live hand: the play we queued in the mirror happens now. Returns how many were moved.
CRSIM_V2_API int32_t crsim_v2_kata_run_pending(CrSimV2Battle* b, int32_t side, int32_t v2) {
    int32_t n = 0;
    const int32_t row = b->tables->v2_card_to_table_card[v2];
    for (int32_t i = 0; i < b->state.commands.count; ++i) {
        auto& q = b->state.commands.items[i];
        if (!q.executed && q.side == side && q.card_id == row && q.run_tick > b->state.tick) { q.run_tick = b->state.tick; ++n; }
    }
    return n;
}
CRSIM_V2_API int32_t crsim_v2_kata_champion(const CrSimV2Battle* b, int32_t side, int32_t slot) {
    return b->engine->champion_unit_id(b->state, side, slot);
}
CRSIM_V2_API int32_t crsim_v2_kata_read(const CrSimV2Battle* b, int32_t* out, int32_t cap) {   // tests: id,side,row,x,y,hp,max
    int32_t n = 0;
    for (int32_t i = 0; i < b->state.holder.live_count && n < cap; ++i) {
        const auto& er = b->state.holder.live[i];
        if (er.kind != KIND_CHARACTER) continue;
        const auto& c = b->state.characters[er.slot];
        const int32_t v[8] = {c.id, c.side & 1, c.unit_id, c.x, c.y, c.hp.hit_points, c.hp.maximum,
                              int32_t(c.is_tower) | (int32_t((c.flags & b->engine->entity_flags().inactive) != 0) << 1)};
        std::memcpy(out + 8 * n++, v, sizeof v);
    }
    return n;
}
} // extern "C"
