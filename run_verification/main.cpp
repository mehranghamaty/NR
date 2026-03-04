// VAE vs PCA verification experiment
#include <iostream>
#include <random>
#include <Eigen/Dense>
#include "vae.h"
#include "graphics.h"

using namespace ml;
using namespace graphics;

// Traditional PCA implementation using Eigen only
Eigen::MatrixXd run_pca(const Eigen::MatrixXd& X, int n_components) {
    Eigen::MatrixXd X_centered = X.rowwise() - X.colwise().mean();
    Eigen::MatrixXd cov = (X_centered.adjoint() * X_centered) / double(X_centered.rows() - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov);
    Eigen::MatrixXd eigvecs = eig.eigenvectors().rowwise().reverse();
    Eigen::MatrixXd X_pca = X_centered * eigvecs.leftCols(n_components);
    return X_pca;
}

int main() {
    std::cout << "Running VAE vs PCA verification experiment..." << std::endl;

    // Generate synthetic 4D data (two clusters)
    int n_samples = 200;
    int n_features = 4;
    Eigen::MatrixXd X(n_samples, n_features);
    std::mt19937 rng(42);
    std::normal_distribution<> dist1(0, 1), dist2(5, 1);
    for (int i = 0; i < n_samples; ++i) {
        if (i < n_samples/2) {
            for (int j = 0; j < n_features; ++j) X(i,j) = dist1(rng);
        } else {
            for (int j = 0; j < n_features; ++j) X(i,j) = dist2(rng);
        }
    }

    // Train VAE (4D -> 2D latent)
    VAE vae(n_features, 2, 32);
    vae.fit(X, 50);
    Eigen::MatrixXd Z = vae.encode(X); // n_samples x 2
    Eigen::MatrixXd X_vae_recon = vae.decode(Z); // n_samples x 4

    // Run PCA (reduce to 2D, reconstruct)
    Eigen::MatrixXd X_pca_latent = run_pca(X, 2); // n_samples x 2
    // For PCA, reconstruct: X_pca_latent * eigvecs^T + mean
    Eigen::MatrixXd X_centered = X.rowwise() - X.colwise().mean();
    Eigen::MatrixXd cov = (X_centered.adjoint() * X_centered) / double(X_centered.rows() - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov);
    Eigen::MatrixXd eigvecs = eig.eigenvectors().rowwise().reverse();
    Eigen::MatrixXd X_pca_recon = X_pca_latent * eigvecs.leftCols(2).transpose();
    X_pca_recon = X_pca_recon.rowwise() + X.colwise().mean();

    // Compare VAE decoder mapping to PCA directions
    // Compute correlation between X_vae_recon and X_pca_recon
    double corr = ((X_vae_recon.array() - X_vae_recon.mean()).matrix().transpose() * (X_pca_recon.array() - X_pca_recon.mean()).matrix())
                  .trace() / (n_samples * n_features);
    std::cout << "Correlation between VAE reconstruction and PCA reconstruction: " << corr << std::endl;

    return 0;
}
