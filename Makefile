CC        := cc
CLANG     := clang
OBJCFLAGS := -O3 -fobjc-arc -Wall -Wextra -Werror -Isrc
LLAMA     ?= third_party/llama.cpp
GGML_LIBS := -I$(LLAMA)/ggml/include -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/src/ggml-metal -L$(LLAMA)/build/bin \
             -Wl,-rpath,"$(abspath $(LLAMA))/build/bin" \
             -lggml -lggml-base -lggml-metal -lggml-cpu

.PHONY: all test test-metal llama clean

all: prevec_pack

prevec_pack: tools/prevec_pack.m $(LLAMA)/ggml/include/ggml-prevec.h src/prevec_lane.h
	$(CLANG) $(OBJCFLAGS) -I$(LLAMA)/ggml/include -L$(LLAMA)/build/bin -Wl,-rpath,"$(abspath $(LLAMA))/build/bin" $< -lggml-base -o $@

test_prevec_lane: tests/test_prevec_lane.c tests/test_prevec_middle.h src/prevec_lane.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -Isrc -Itests $< -o $@

$(LLAMA)/ggml/include/ggml-prevec.h:
	@test -e $@ || { echo "$(LLAMA) is missing: run make llama first" >&2; exit 1; }

test_prevec_pack: tests/test_prevec_pack.m tests/test_prevec_common.h tests/test_prevec_middle.h $(LLAMA)/ggml/include/ggml-prevec.h src/prevec_lane.h
	$(CLANG) $(OBJCFLAGS) -Itests -I$(LLAMA)/ggml/include -L$(LLAMA)/build/bin -Wl,-rpath,"$(abspath $(LLAMA))/build/bin" $< -lggml-base -framework Foundation -o $@

test: test_prevec_lane test_prevec_pack prevec_pack
	./test_prevec_lane
	./test_prevec_pack ./prevec_pack tools/pack.sh

llama:
	./tools/setup_llama_cpp.sh

test_prevec_ggml_metal: tests/test_prevec_ggml_metal.m tests/test_prevec_common.h tests/test_prevec_middle.h $(LLAMA)/ggml/include/ggml-prevec.h \
                        $(LLAMA)/ggml/src/ggml-metal/ggml-metal-device.h $(LLAMA)/ggml/src/ggml-metal/ggml-metal-impl.h src/prevec_lane.h
	$(CLANG) $(OBJCFLAGS) -Itests $< $(GGML_LIBS) -framework Foundation -o $@

test_prevec_mode: tests/test_prevec_mode.cpp $(LLAMA)/ggml/include/ggml-prevec.h $(LLAMA)/src/llama-ext.h $(LLAMA)/include/llama.h
	clang++ -O2 -std=c++17 -Wall -Wextra -Werror $< -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/src -L$(LLAMA)/build/bin \
	        -Wl,-rpath,"$(abspath $(LLAMA))/build/bin" -lllama -lggml -lggml-base -o $@

test-metal: test_prevec_ggml_metal test_prevec_mode prevec_pack
	./test_prevec_ggml_metal ./prevec_pack
	./test_prevec_mode ./prevec_pack $(LLAMA)/build/bin/llama-server

clean:
	rm -f prevec_pack test_prevec_lane test_prevec_pack test_prevec_ggml_metal test_prevec_mode
