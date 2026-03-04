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
    std::mt19937 rng(41);
    std::normal_distribution<> dist1(0, 1), dist2(5, 1);
    for (int i = 0; i < n_samples; ++i) {
        if (i < n_samples/2) {
            for (int j = 0; j < n_features; ++j) X(i,j) = dist1(rng);
        } else {
            for (int j = 0; j < n_features; ++j) X(i,j) = dist2(rng);
        }
    }

    // Scale data to [0, 1] for VAE (sigmoid output)
    double X_min = X.minCoeff();
    double X_max = X.maxCoeff();
    Eigen::MatrixXd X_scaled = (X.array() - X_min) / (X_max - X_min);

    // Train VAE: VAE(input_dim, hidden_dim, latent_dim, lr)
    int hidden_dim = 128;
    int latent_dim = 2;
    double lr = 0.005;
    VAE vae(n_features, hidden_dim, latent_dim, lr);
    int epochs = 2000;
    int batch_size = 32;
    std::cout << "Training VAE (hidden=" << hidden_dim << ", latent=" << latent_dim
              << ", lr=" << lr << ", batch=" << batch_size << ") for " << epochs << " epochs..." << std::endl;
    auto history = vae.fit(X_scaled, epochs, batch_size);
    // Print training progress
    std::cout << "Training loss (first/mid/last): "
              << history.front().total_loss << " / "
              << history[epochs/2].total_loss << " / "
              << history.back().total_loss << std::endl;
    std::cout << "Final recon_loss=" << history.back().reconstruction_loss
              << "  kl=" << history.back().kl_divergence << std::endl;
    Eigen::MatrixXd Z = vae.encode(X_scaled); // n_samples x 2
    Eigen::MatrixXd X_vae_recon_scaled = vae.decode(Z); // n_samples x 4 in [0,1]
    // Rescale back to original range
    Eigen::MatrixXd X_vae_recon = X_vae_recon_scaled.array() * (X_max - X_min) + X_min;

    // Check for NaN in VAE output
    if (X_vae_recon.array().isNaN().any()) {
        std::cerr << "WARNING: VAE reconstruction contains NaN values! Training may have diverged." << std::endl;
        std::cerr << "VAE latent Z first 5 rows:" << std::endl << Z.topRows(5) << std::endl;
    }

    // Run PCA (reduce to 2D, reconstruct)
    Eigen::MatrixXd X_pca_latent = run_pca(X, 2); // n_samples x 2
    Eigen::MatrixXd X_centered = X.rowwise() - X.colwise().mean();
    Eigen::MatrixXd cov = (X_centered.adjoint() * X_centered) / double(X_centered.rows() - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov);
    Eigen::MatrixXd eigvecs = eig.eigenvectors().rowwise().reverse();
    Eigen::MatrixXd X_pca_recon = X_pca_latent * eigvecs.leftCols(2).transpose();
    X_pca_recon = X_pca_recon.rowwise() + X.colwise().mean();

    // Print first 5 rows of original, VAE recon, PCA recon
    std::cout << "\n--- First 5 samples ---" << std::endl;
    std::cout << "Original X:" << std::endl;
    std::cout << X.topRows(5) << std::endl;
    std::cout << "\nVAE reconstruction:" << std::endl;
    std::cout << X_vae_recon.topRows(5) << std::endl;
    std::cout << "\nPCA reconstruction:" << std::endl;
    std::cout << X_pca_recon.topRows(5) << std::endl;

    // Compute per-element reconstruction errors
    double vae_mse = (X - X_vae_recon).array().square().mean();
    double pca_mse = (X - X_pca_recon).array().square().mean();
    std::cout << "\n--- Reconstruction MSE ---" << std::endl;
    std::cout << "VAE MSE:  " << vae_mse << std::endl;
    std::cout << "PCA MSE:  " << pca_mse << std::endl;

    // Proper Pearson correlation: flatten both matrices and correlate
    Eigen::Map<const Eigen::VectorXd> vae_flat(X_vae_recon.data(), X_vae_recon.size());
    Eigen::Map<const Eigen::VectorXd> pca_flat(X_pca_recon.data(), X_pca_recon.size());
    double vae_mean = vae_flat.mean();
    double pca_mean = pca_flat.mean();
    Eigen::VectorXd vae_c = vae_flat.array() - vae_mean;
    Eigen::VectorXd pca_c = pca_flat.array() - pca_mean;
    double corr = vae_c.dot(pca_c) / (vae_c.norm() * pca_c.norm());
    std::cout << "\nPearson correlation between VAE and PCA reconstructions: " << corr << std::endl;

    // Also correlate reconstructions with original
    Eigen::Map<const Eigen::VectorXd> orig_flat(X.data(), X.size());
    double orig_mean = orig_flat.mean();
    Eigen::VectorXd orig_c = orig_flat.array() - orig_mean;
    double corr_vae_orig = vae_c.dot(orig_c) / (vae_c.norm() * orig_c.norm());
    double corr_pca_orig = pca_c.dot(orig_c) / (pca_c.norm() * orig_c.norm());
    std::cout << "Correlation VAE recon vs original:  " << corr_vae_orig << std::endl;
    std::cout << "Correlation PCA recon vs original:  " << corr_pca_orig << std::endl;

    return 0;
}
