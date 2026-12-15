CC=gcc
CFLAGS=-c -Wall -Wextra -Wpedantic -O3
LDFLAGS=-lm
DEBUGFLAGS=-g
SOURCES=main.c randomsysex.c sysex.c
OBJECTS=$(SOURCES:.c=.o)
EXECUTABLE=randomsysex

all: $(SOURCES) $(EXECUTABLE)

$(EXECUTABLE): $(OBJECTS)
	$(CC) $(OBJECTS) -o $@ $(LDFLAGS) $(DEBUGFLAGS)

.cpp.o:
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) $(DEBUGFLAGS)

clean:
	rm -rf *.o $(EXECUTABLE)
