CC = gcc
CFLAGS = -O3 -std=c11 -fPIC -Wall -Wextra
LDFLAGS = -shared -lm
TARGET = libsortbuslines.so
SRCS = financial_engine.c
OBJS = $(SRCS:.c=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -shared -o $(TARGET) $(OBJS) -lm

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
