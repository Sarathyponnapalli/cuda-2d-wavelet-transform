CC = g++
BINDIR = ../../bin
PROJECT = $(BINDIR)/DWT_Serial
SRC = DWT_serial.cpp
LIBS = `pkg-config --cflags --libs opencv4`

$(PROJECT) : $(SRC)
	mkdir -p $(BINDIR)
	$(CC) -O2 $(SRC) -o $(PROJECT) $(LIBS)
