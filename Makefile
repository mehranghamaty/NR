BUILD_DIR := build

.PHONY: all build run-health run-car clean rebuild

all: build

build:
	@cmake -B $(BUILD_DIR) -S . -Wno-dev
	@cmake --build $(BUILD_DIR)

run-pca: build
	@cd pca_experiment && ../$(BUILD_DIR)/pca_experiment

run-vae: build
	@cd vae_experiment && ../$(BUILD_DIR)/vae_experiment

run-verification: build
	@cd run_verification && ../$(BUILD_DIR)/run_verification

clean:
	@rm -rf $(BUILD_DIR)

rebuild: clean build
