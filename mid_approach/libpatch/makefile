CC=gcc
CFLAGS=-Wall -Wextra -Wpedantic -march=native
LDFLAGS=-lm
DEBUGFLAGS=-g -O3
LIBFLAGS=-fPIC -shared -O3
SOURCES=main.c randompatch.c sysex.c
OBJECTS=$(SOURCES:.c=.o)
EXECUTABLE=randomsysex
LIBRARY=libpatch.so

all: $(SOURCES) $(EXECUTABLE)

install: $(LIBRARY)

# Can't figure out how to do -o files with -fPIC
$(LIBRARY): $(SOURCES)
	$(CC) $(LIBFLAGS) $(LDFLAGS) $(CFLAGS)   -o $@ $(SOURCES)

$(EXECUTABLE): $(OBJECTS)
	$(CC) $(LDFLAGS) $(CFLAGS) $(DEBUGFLAGS) -o $@ $(OBJECTS)

clean:
	rm -rf *.o $(EXECUTABLE) $(LIBRARY)
