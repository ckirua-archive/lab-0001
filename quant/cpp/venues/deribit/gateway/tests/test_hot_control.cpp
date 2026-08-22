#include "deribit_gateway/hot_control.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <string>

using deribit::gateway::HotControlReader;
using deribit::gateway::HotControlSnapshot;
using deribit::gateway::HotControlWriter;
using deribit::gateway::HotInstrumentParams;

static int fails = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++fails;                                                               \
    }                                                                        \
  } while (0)

int main() {
  const std::string name = "deribit_mm_hot_ctrl_test";
  ::shm_unlink(name.c_str());

  HotControlWriter w(name);
  CHECK(w.open(true));

  HotControlSnapshot snap;
  snap.seq = 7;
  snap.ts_ns = 123456789ULL;
  snap.master_enabled = true;
  snap.pause = false;
  snap.post_only = true;
  snap.requote_min_ms = 1000.0;
  snap.tick_eps = 1.0;
  HotInstrumentParams ip;
  ip.instrument = "BTC-PERPETUAL";
  ip.enabled = true;
  ip.half_spread_bps = 3.5;
  ip.reservation_bps = -0.25;
  ip.layer_step_bps = 1.0;
  ip.clip_amount = 10.0;
  ip.tick_size = 0.5;
  ip.n_bid_layers = 2;
  ip.n_ask_layers = 1;
  snap.instruments.push_back(ip);
  CHECK(w.publish(snap));

  HotControlReader r(name);
  CHECK(r.attach());
  auto got = r.try_read();
  CHECK(got.has_value());
  CHECK(got->seq == 7);
  CHECK(got->master_enabled);
  CHECK(got->post_only);
  CHECK(got->instruments.size() == 1);
  CHECK(got->instruments[0].instrument == "BTC-PERPETUAL");
  CHECK(got->instruments[0].half_spread_bps == 3.5);
  CHECK(got->instruments[0].clip_amount == 10.0);
  CHECK(got->instruments[0].n_bid_layers == 2);

  w.close(true);
  r.detach();

  if (fails) {
    std::fprintf(stderr, "%d checks failed\n", fails);
    return 1;
  }
  std::fprintf(stderr, "test_hot_control ok\n");
  return 0;
}
