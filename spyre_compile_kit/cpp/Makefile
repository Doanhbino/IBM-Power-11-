# Server (Power11, native):   make FF=/root/miniforge3/envs/ffenv          -> ./camcore   (real RTSP via libav)
# Dev (no libav):              make dev                                      -> ./camcore_dev (synthetic frames)
CXX   ?= g++
FF    ?= /root/miniforge3/envs/ffenv
OPT   := -O3 -std=c++20 -Wall -Wextra -pthread
ARCH  := $(shell uname -m)
ifeq ($(ARCH),ppc64le)
  MARCH := -mcpu=power10   # Power11 runs Power10 code; GCC 11 has no power11 target
else
  MARCH := -march=native
endif

camcore: camcore.cpp
	$(CXX) $(OPT) $(MARCH) -DCAMCORE_LIBAV -I$(FF)/include $< -o $@ -L$(FF)/lib -lavformat -lavcodec -lswscale -lavutil -ldl -Wl,-rpath,$(FF)/lib

dev: camcore.cpp
	$(CXX) $(OPT) $(MARCH) $< -o camcore_dev -ldl

clean:
	rm -f camcore camcore_dev
.PHONY: dev clean
