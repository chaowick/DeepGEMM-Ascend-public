// 实验桥接层：使用安装的 TileXR 公共 API，不复制其设备实现。
#include "tilexr_straggler.h"

extern "C" int MegaMoETileXRCreate(int rank, int ranks, const char* output,
                                  void** comm, void** detector) {
    *comm = nullptr;
    *detector = nullptr;
    int status = TileXRCommInitRankMemoryDomain(41, ranks, rank, comm);
    if (status != 0) return status;
    TileXRStragglerConfig config {};
    status = TileXRStragglerConfigDefault(&config);
    if (status == 0) {
        config.clockSyncSamples = 64;
        config.clockSyncWarmupSamples = 8;
        config.maxCalibrationAgeMs = 300000;
        config.outputDir = output;
        status = TileXRStragglerCreate(*comm, &config, detector);
    }
    if (status != 0) {
        TileXRCommDestroy(*comm);
        *comm = nullptr;
    }
    return status;
}

extern "C" int MegaMoETileXRCalibrate(void* detector, void* stream, int rank,
                                     uint64_t* result) {
    TileXRClockSyncResult clock {};
    int status = TileXRClockSynchronize(detector, static_cast<aclrtStream>(stream), &clock);
    if (status != 0) return status;
    TileXRClockDriftModel model {};
    status = TileXRClockGetDriftModel(detector, rank, &model);
    if (status == 0) {
        result[0] = model.state;
        result[1] = clock.ranks[rank].errorBoundCycles;
        result[2] = clock.generation;
        result[3] = clock.cyclesPerSecond;
    }
    return status;
}

extern "C" int MegaMoETileXRDestroy(void* comm, void* detector) {
    if (detector != nullptr) {
        const int status = TileXRStragglerDestroy(detector);
        if (status != 0) return status;
    }
    return comm == nullptr ? 0 : TileXRCommDestroy(comm);
}
