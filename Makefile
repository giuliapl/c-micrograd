CFLAGS ?= -O2
LDLIBS += -lm

objects := lizard.o value.o neuron.o layer.o mlp.o
deps := $(objects:.o=.d)

.PHONY: all clean

all: lizard

lizard: $(objects)
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

clean:
	$(RM) lizard $(objects) $(deps)

-include $(deps)
