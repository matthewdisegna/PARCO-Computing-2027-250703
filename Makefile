CC = gcc-14
CFLAGS = -O3 -Wall -Wextra -fopenmp
SRC = 0src/graph.c 0src/triangle_count.c 0src/main.c
BIN_DIR = bin
TARGET = $(BIN_DIR)/triangle_count

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -rf $(BIN_DIR)

.PHONY: all clean