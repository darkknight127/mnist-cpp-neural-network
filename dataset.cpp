uint32_t swap32(uint32_t n) {
	return ((n & 0x000000FF) << 24 |
		(n & 0x0000FF00) << 8 | 
		(n & 0x00FF0000) >> 8 |
		(n & 0xFF000000) >> 24);
}

typedef struct Datapoint {
	float *data;	
	uint8_t label; // 0 ... 9
} Datapoint;

typedef struct Dataset {
	Datapoint *datapoints;
	
	int size;
	int rows;
	int cols;
	int labels_count;
} Dataset;

float normalizePixel(uint8_t pixel_value) {	
	return pixel_value / 255.0f;
}

uint8_t* parseImagesFp(FILE *images_fp, int *images_count, int *image_rows, int *image_cols) {
	uint32_t header[IMAGES_HEADER_SIZE];
	if (fread(header, sizeof(header[0]), IMAGES_HEADER_SIZE, images_fp) != IMAGES_HEADER_SIZE) {
		printf("Error reading images header!");
		return NULL;
	}
		
	for (int i = 0; i < IMAGES_HEADER_SIZE; i++)
		header[i] = swap32(header[i]);
		
	if (header[0] != MNIST_IMAGES_MAGIC) {
	    printf("Invalid MNIST images magic number!");
	    return NULL;
	}
	
	*images_count = (int)header[1], *image_rows = (int)header[2], *image_cols = (int)header[3];
	if (*images_count <= 0 || *image_rows <= 0 || *image_cols <= 0)
    	return NULL;
    
	size_t total_pixels = (size_t)(*images_count) * (*image_rows) * (*image_cols);
	
	uint8_t *images_data = (uint8_t*)malloc(total_pixels * sizeof(uint8_t));
	if (!images_data) {
		printf("Failed to allocate memory for images data!");
		return NULL;
	}
	
	if (fread(images_data, sizeof(*images_data), total_pixels, images_fp) != total_pixels) {
		printf("Error reading images data!");
		free(images_data);
		return NULL;
	}
	
	return images_data;
}

uint8_t* parseLabelsFp(FILE *labels_fp, int *labels_count) {
	uint32_t header[LABELS_HEADER_SIZE];
	if (fread(header, sizeof(header[0]), LABELS_HEADER_SIZE, labels_fp) != LABELS_HEADER_SIZE) {
		printf("Error reading labels header!");
		return NULL;
	}
	
	for (int i = 0; i < LABELS_HEADER_SIZE; i++)
		header[i] = swap32(header[i]);
		
	if (header[0] != MNIST_LABELS_MAGIC) {
	    printf("Invalid MNIST labels magic number!");
	    return NULL;
	}
		
	*labels_count = (int)header[1];
	if (*labels_count <= 0)
	    return NULL;
	
	uint8_t *labels_data = (uint8_t*)malloc(*labels_count * sizeof(uint8_t));
	if (!labels_data) {
		printf("Failed to allocate memory for labels data!");
		return NULL;
	}
	
	if (fread(labels_data, sizeof(*labels_data), (size_t)*labels_count, labels_fp) != (size_t)*labels_count) {
		printf("Error reading labels data!");
		free(labels_data);
		return NULL;
	}
	
	return labels_data;
}

Dataset parseMNISTDataset(FILE *images_fp, FILE *labels_fp) {
	int images_count, image_rows, image_cols;
	int labels_count;
	
	uint8_t *images_data = parseImagesFp(images_fp, &images_count, &image_rows, &image_cols);
	if (!images_data) {
		printf("Failed to allocate memory for images data!");
		return (Dataset){0};
	}
	
	uint8_t *labels_data = parseLabelsFp(labels_fp, &labels_count);
	if (!labels_data) {
		printf("Failed to allocate memory for labels data!");
		free(images_data);
		return (Dataset){0};
	}
	
	if (labels_count != images_count) {
		printf("Dataset size mismatch!");
		free(images_data);
		free(labels_data);
		return (Dataset){0};
	}

	Datapoint *datapoints = (Datapoint*)malloc(images_count * sizeof(Datapoint));
	if (!datapoints) {
		printf("Failed to allocate memory for datapoints!");
		free(images_data);
		free(labels_data);
		return (Dataset){0};
	}
	
	size_t datapoint_size = (size_t)image_rows * image_cols;
	for (int i = 0; i < images_count; i++) {
		datapoints[i].data = (float*)malloc(datapoint_size * sizeof(float));
		if (!datapoints[i].data) {
		    for (int j = 0; j < i; j++)
		        free(datapoints[j].data);
		
		    free(datapoints);
		    free(images_data);
		    free(labels_data);
		
		    return (Dataset){0};
		}
		
		for (int j = 0; j < datapoint_size; j++) {
			datapoints[i].data[j] = normalizePixel(images_data[i * datapoint_size + j]);
		}
		
		datapoints[i].label = labels_data[i];
	}
	
	free(images_data);
	free(labels_data);
	
	Dataset dataset = {
		.datapoints = datapoints,
		.size = images_count,
		.rows = image_rows,
		.cols = image_cols,
		.labels_count = labels_count
	};
	
	return dataset;
}

Dataset loadMNISTDataset(const char *images_file_path, const char *labels_file_path) {
	if (!images_file_path || !labels_file_path) {
		printf("Please provide valid file paths!");
		return (Dataset){0};
	}
	
	FILE *images_fp = fopen(images_file_path, "rb");
	if (!images_fp) {
		printf("Failed to read images file!");
		return (Dataset){0};
	}
	
	FILE *labels_fp = fopen(labels_file_path, "rb");
	if (!labels_fp) {
		printf("Failed to read labels file!");
		free(images_fp);
		return (Dataset){0};
	}

	Dataset dataset = parseMNISTDataset(images_fp, labels_fp);
	fclose(images_fp);
	fclose(labels_fp);

	return dataset;
}

void shuffleDataset(Dataset *dataset) {
	if (!dataset || !dataset->datapoints || dataset->size < 2)
        return;
    
    for (int i = dataset->size - 1; i > 0; i--) {
		// Since RAND_MAX = 32767 = 2^15 - 1 in Windows, 
		// rand() generates a value between 0 and RAND_MAX, 

		// we can shift a given random number by 15 places to the left,
		// and add another 15 bits random number, the result occupies
		// 30 bits, resulting in a random number between 0 and 2^30 - 1

		uint32_t random_value = ((uint32_t)rand() << 15) | (uint32_t)rand();
        int j = random_value % (i + 1);

        Datapoint temp = dataset->datapoints[i];
        dataset->datapoints[i] = dataset->datapoints[j];
        dataset->datapoints[j] = temp;
    }
}

void freeDataset(Dataset *dataset) {
	if (!dataset)
		return;

	for (int i = 0; i < dataset->size; i++)
		free(dataset->datapoints[i].data);
		
    free(dataset->datapoints);
    *dataset = (Dataset){0};
}

// Assumes pixel value varies from 0 ... 1
char pixelToChar(float pixel) {
	char intensity_map[] = " .:-=+*#%@";
	return intensity_map[(int)(pixel * 9)];
}

void presentDatapoint(Dataset *dataset, int dp_index) {
	if (!dataset || dp_index < 0 || dp_index >= dataset->size)
		return;
	
	Datapoint *dp = &dataset->datapoints[dp_index];
	
	for (int i = 0; i < dataset->rows; i++) {
		for (int j = 0; j < dataset->cols; j++) {
			printf("%c", pixelToChar(dp->data[i * (dataset->cols) + j]));
		}
		printf("\n");
	}
	printf("Label: %u\n\n", dp->label);
}
