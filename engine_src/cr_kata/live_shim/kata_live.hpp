#pragma once
#include <cstdint>
struct KataUnit { int32_t sim_id, side, unit_row, x, y, hp_ppm, shield_ppm, deploy_ms, deploy_index; };
struct KataTower { int32_t side, king, x, hp_ppm; };
namespace crsim {
class BattleEngine; struct BattleState;
void kata_sync_world(const BattleEngine&, BattleState&, KataUnit*, int, const KataTower*, int, const int32_t*, int32_t*);
}
