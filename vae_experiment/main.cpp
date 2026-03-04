
#include <iostream>
#include <random>
#include <Eigen/Dense>
#include "vae.h"
#include "graphics.h"

using namespace ml;
using namespace graphics;

int main() {
    std::cout << "Running VAE experiment..." << std::endl;

    // Generate synthetic 3D data (two clusters)
    int n_samples = 200;
    int n_features = 3;
    Eigen::MatrixXd X(n_samples, n_features);
    std::mt19937 rng(123);
    std::normal_distribution<> dist1(0, 1), dist2(5, 1);
    for (int i = 0; i < n_samples; ++i) {
        if (i < n_samples/2) {
            X(i,0) = dist1(rng);
            X(i,1) = dist1(rng);
            X(i,2) = dist1(rng);
        } else {
            X(i,0) = dist2(rng);
            X(i,1) = dist2(rng);
            X(i,2) = dist2(rng);
        }
    }

    // Run VAE to encode to 2D latent space
    VAE vae(n_features, 2, 32); // input_dim, latent_dim, hidden_dim
    vae.fit(X, 50); // 50 epochs
    Eigen::MatrixXd Z = vae.encode(X); // Z: n_samples x 2

    // Prepare data for plotting
    std::vector<double> x_vals, y_vals;
    for (int i = 0; i < n_samples; ++i) {
        x_vals.push_back(Z(i,0));
        y_vals.push_back(Z(i,1));
    }

    // Plot using graphics library
    Graph scatter(800, 600, GraphType::Scatter);
    scatter.set_title("VAE: 2D Latent Space");
    scatter.set_x_label("z1");
    scatter.set_y_label("z2");
    scatter.add_series({"VAE Latent", x_vals, y_vals, Colors::Red});
    Canvas plot = scatter.render();
    plot.save_png("vae_latent.png");

    std::cout << "VAE completed. Plot saved as vae_latent.png" << std::endl;
    return 0;
}
