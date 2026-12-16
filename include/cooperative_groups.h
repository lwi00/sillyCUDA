// sillyCUDA: cooperative groups are device-only; sillycc maps them to Metal
// (tools/silly_device.metal). The host only needs the namespace to exist.
#pragma once
namespace cooperative_groups {}
