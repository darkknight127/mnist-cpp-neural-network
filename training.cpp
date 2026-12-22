uint8_t predict(Network *net, Datapoint *dp) {
    feedForward(net, dp);
    
    // Predicted value is the same as the index of
    // the max value in the outputLayer activations
    uint8_t predicted_value = 0;

    DenseLayer *outputLayer = &net->outputLayer;

    for (int i = 0; i < outputLayer->num_neurons; i++) {
        if (outputLayer->activations[i] > outputLayer->activations[predicted_value])
            predicted_value = (uint8_t)i;
    }

    return predicted_value;
}

void train(Network *net, Dataset *dataset) {
    if (!net || dataset->size <= 0)
        return;

    float loss, acc_loss; // Accumulated loss
    int correct_guesses;
    uint8_t predicted_value;

    for (int i = 1; i <= ITER_COUNT; i++) {
        acc_loss = 0;
        correct_guesses = 0;

        for (int j = 0; j < dataset->size; j++) {
            Datapoint dp = dataset->datapoints[j];

            predicted_value = predict(net, &dp);
            if (predicted_value == dp.label)
			    correct_guesses++;
            
            loss = -logf(net->outputLayer.activations[dp.label]);
            acc_loss += loss;

            if (j == 0 || j == dataset->size - 1 || j % TRAIN_LOG_INTERVAL == 0) {
                presentDatapoint(dataset, j);
                displayOutputLayer(&net->outputLayer);

                printf("\nEpoch %d, Datapoint #%d:\n- Avg Loss: %f%\n- Accuracy: %f%\n", 
                    i, j, 100.0f * acc_loss / (j + 1), 100.0f * correct_guesses / (j + 1));
                
                if (WAIT_FOR_USER) {
                    printf("\nTap Enter to continue training...");
                    getchar();
                }
                    
            }
            
            feedBackward(net, dp.label);
        }

        printf("\nEpoch %d results:\n- Avg Loss: %f%\n- Accuracy: %f% (%d guesses out of %d)\n", 
            i, 100.0f * acc_loss / dataset->size, 100.0f * correct_guesses / dataset->size, correct_guesses, dataset->size);
            
        shuffleDataset(dataset);
    }
}

void test(Network *net, Dataset *testing_dataset) {
    if (!net || testing_dataset->size <= 0)
        return;

    float error, acc_error = 0;	// Accumulated error
	int correct_guesses = 0;
	uint8_t predicted_value;
	
	for (int i = 0; i < testing_dataset->size; i++) {
		Datapoint dp = testing_dataset->datapoints[i];

		predicted_value = predict(net, &dp);
		if (predicted_value == dp.label)
			correct_guesses++;
		
		error = -logf(net->outputLayer.activations[dp.label]);
		acc_error += error;

		if (i == 0 || i == testing_dataset->size - 1 || i % TEST_LOG_INTERVAL == 0) {
			presentDatapoint(testing_dataset, i);
			displayOutputLayer(&net->outputLayer);
			
            printf("\nDatapoint #%d:\n- Avg Loss: %f%\n- Accuracy: %f%\n", 
                i, 100.0f * acc_error / (i + 1), 100.0f * correct_guesses / (i + 1));
			
            if (WAIT_FOR_USER) {
                printf("\nTap Enter to continue testing...");
                getchar();
            }
		}
	}
	
	printf("\nTesting results:\n- Avg Loss: %f%\n- Accuracy: %f% (%d guesses out of %d)\n", 
        100.0f * acc_error / testing_dataset->size, 100.f * correct_guesses / testing_dataset->size, correct_guesses, testing_dataset->size);
}
