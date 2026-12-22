// Set to 1 to pause after progress logs and after training.
#define WAIT_FOR_USER 0

// MNIST IDX headers
#define IMAGES_HEADER_SIZE 4
#define LABELS_HEADER_SIZE 2
#define MNIST_IMAGES_MAGIC 2051
#define MNIST_LABELS_MAGIC 2049

// Network serialization
#define NUM_HIDDEN_LAYERS_MAX 16
const uint32_t MODEL_BIN_MAGIC = 561348792;

// Training and evaluation
#define LEARNING_RATE 0.01
#define ITER_COUNT 10
#define TRAIN_LOG_INTERVAL 10000
#define TEST_LOG_INTERVAL 1000
