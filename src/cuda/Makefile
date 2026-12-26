NVCC = nvcc
BINDIR = ../../bin
PROJECT = $(BINDIR)/DWT_CUDA
SRC = DWT_CUDA.cu
LIBS = `pkg-config --cflags --libs opencv4`

$(PROJECT) : $(SRC)
	mkdir -p $(BINDIR)
	$(NVCC) -std=c++17 -O2 $(SRC) -o $(PROJECT) $(LIBS)
