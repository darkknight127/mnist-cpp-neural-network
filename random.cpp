float uniform_random() {
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

float normal_random() {
	static int has_spare = 0;
    static float spare;
    
    if (has_spare) {
    	has_spare = 0;
    	return spare;
	}
	    
    float u1 = uniform_random();
    float u2 = uniform_random();

    // If u1 is null, replace it with a small value != 0, 
    // because we're plugging it into logf, 
    // and it requires stricly positive values!
    if (u1 == 0) 
        u1 = 1e-7f;

    float radius = sqrtf(-2 * logf(u1));
    float angle = 2 * M_PI * u2;
    
    float z = radius * cosf(angle);
    
    spare = radius * sinf(angle);
    has_spare = 1;
    
    return z;
}

// Assumes fan_in is fed strictly positive
float he_init(int fan_in) {
    float stddev = sqrtf(2.0f / fan_in);

    // Standard normal random value (Box-Muller method)
    return normal_random() * stddev;
}
