# DRAM → HBM 带宽

H20，pinned 内存，`cudaMemcpyBatchAsync`，每卡一个进程，不起服务。测试程序见
[h2d_bw.py](../../../../utils/h2d_bw/h2d_bw.py)。本地 NUMA 内存，单卡整批传输约 57.6 GB/s；
GPU 1、2 共享上行链路时每卡约 36.6 GB/s；八卡合计约 376 GB/s。
