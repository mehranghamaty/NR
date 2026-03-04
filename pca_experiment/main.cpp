
#include <iostream>
#include <random>
#include <Eigen/Dense>

#include <iostream>
#include <random>
#include <Eigen/Dense>
#include "graphics.h"

using namespace graphics;


// Traditional PCA implementation using Eigen only
Eigen::MatrixXd run_pca(const Eigen::MatrixXd& X, int n_components) {
    Eigen::MatrixXd X_centered = X.rowwise() - X.colwise().mean();
    Eigen::MatrixXd cov = (X_centered.adjoint() * X_centered) / double(X_centered.rows() - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(cov);
    Eigen::VectorXd eigvals = eig.eigenvalues().reverse();
    Eigen::MatrixXd eigvecs = eig.eigenvectors().rowwise().reverse();
    Eigen::MatrixXd X_pca = X_centered * eigvecs.leftCols(n_components);
    return X_pca;
}

Color pc3_to_color(double pc3, double min_pc3, double max_pc3) {
    // Map PC3 value to a color gradient (blue to red)
    double t = (pc3 - min_pc3) / (max_pc3 - min_pc3);
    t = std::max(0.0, std::min(1.0, t));
    uint8_t r = static_cast<uint8_t>(220 * t + 50 * (1-t));
    uint8_t g = static_cast<uint8_t>(50);
    uint8_t b = static_cast<uint8_t>(220 * (1-t) + 50 * t);
    return Color{r, g, b, 255};
}

int main() {
    std::cout << "Running traditional PCA experiment (4D data)..." << std::endl;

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

    // Run PCA to reduce to 3D
    Eigen::MatrixXd X_pca = run_pca(X, 3); // n_samples x 3

    // 2D projection (PC1 vs PC2)
    std::vector<double> x_vals, y_vals;
    for (int i = 0; i < n_samples; ++i) {
        x_vals.push_back(X_pca(i,0));
        y_vals.push_back(X_pca(i,1));
    }
    Graph scatter2d(800, 600, GraphType::Scatter);
    scatter2d.set_title("PCA: 2D Projection (PC1 vs PC2)");
    scatter2d.set_x_label("PC1");
    scatter2d.set_y_label("PC2");
    scatter2d.add_series({"PCA 2D", x_vals, y_vals, Colors::Blue});
    Canvas plot2d = scatter2d.render();
    plot2d.save_png("pca_2d.png");

    // Color-coded 2D plot for 3D projection (PC1 vs PC2, color by PC3)
    double min_pc3 = X_pca.col(2).minCoeff();
    double max_pc3 = X_pca.col(2).maxCoeff();
    std::vector<DataSeries> colored_points;
    for (int i = 0; i < n_samples; ++i) {
        Color c = pc3_to_color(X_pca(i,2), min_pc3, max_pc3);
        DataSeries pt{"", {X_pca(i,0)}, {X_pca(i,1)}, c};
        colored_points.push_back(pt);
    }
    Graph scatter3d(800, 600, GraphType::Scatter);
    scatter3d.set_title("PCA: 3D Projection (PC1 vs PC2, color=PC3)");
    scatter3d.set_x_label("PC1");
    scatter3d.set_y_label("PC2");
    for (const auto& pt : colored_points) scatter3d.add_series(pt);
    Canvas plot3d = scatter3d.render();
    plot3d.save_png("pca_3d_color.png");

    std::cout << "PCA completed. 2D plot: pca_2d.png, 3D color plot: pca_3d_color.png" << std::endl;
    return 0;
}
