// export_5abcd_moments.cpp
// Exports exact finite-q Dual-Sieve benchmark moments m_0..m_20, exact support [a, b],
// exact threshold tau = mu_1, exact tau_minus = max{s < tau}, and exact FP/TP
// for instances 5A, 5B, 5C, 5D into JSON for Item 1 Markov-Stieltjes / Lukacs SOS testing.
//
// Compile: g++ -O3 -std=c++17 export_5abcd_moments.cpp -o export_5abcd_moments

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using cd = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;

void dft_md(std::vector<cd>& data, int q, int m, int sign) {
    int total = 1;
    for (int i = 0; i < m; ++i) total *= q;
    std::vector<cd> W(q * q);
    for (int a = 0; a < q; ++a)
        for (int b = 0; b < q; ++b) {
            double ang = sign * 2.0 * PI * ((a * b) % q) / q;
            W[a * q + b] = cd(std::cos(ang), std::sin(ang));
        }
    int stride = 1;
    std::vector<cd> buf(q);
    for (int axis = 0; axis < m; ++axis) {
        int block = stride * q;
        for (int base = 0; base < total; base += block) {
            for (int off = 0; off < stride; ++off) {
                for (int k = 0; k < q; ++k) {
                    cd acc(0.0, 0.0);
                    const cd* wrow = &W[k * q];
                    int idx = base + off;
                    for (int j = 0; j < q; ++j, idx += stride) acc += data[idx] * wrow[j];
                    buf[k] = acc;
                }
                int idx = base + off;
                for (int k = 0; k < q; ++k, idx += stride) data[idx] = buf[k];
            }
        }
        stride = block;
    }
}

inline int center_mod(int x, int q) {
    x %= q;
    if (x < 0) x += q;
    return (x > q / 2) ? (x - q) : x;
}

inline double chi_hat_cbd(int u, int q, int eta) {
    double c = std::cos(PI * u / q);
    double r = 1.0;
    for (int i = 0; i < 2 * eta; ++i) r *= c;
    return r;
}

struct CaseSpec {
    std::string id;
    int q, n1, m, sub_m, eta;
    uint64_t seed;
    int R2;
};

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "data/5abcd_moments.json";
    std::vector<CaseSpec> cases = {
        {"5A_R35", 17, 2, 4, 4, 1, 20261129ULL, 35},
        {"5A_R60", 17, 2, 4, 4, 1, 20261129ULL, 60},
        {"5B_R45", 17, 2, 4, 3, 1, 20261129ULL, 45},
        {"5B_R140", 17, 2, 4, 3, 1, 20261129ULL, 140},
        {"5C_R80", 17, 2, 4, 2, 1, 20261129ULL, 80},
        {"5D_R12", 7,  4, 6, 4, 1, 20261131ULL, 12},
    };

    std::ofstream ofs(out_path);
    ofs << std::setprecision(17);
    ofs << "[\n";

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& cs = cases[ci];
        std::mt19937_64 rng(cs.seed);
        std::vector<std::vector<int>> A1(cs.m, std::vector<int>(cs.n1));
        for (int r = 0; r < cs.m; ++r)
            for (int c = 0; c < cs.n1; ++c)
                A1[r][c] = static_cast<int>(rng() % cs.q);

        int qm = 1;
        for (int i = 0; i < cs.m; ++i) qm *= cs.q;

        std::vector<int> norm2_all(qm);
        std::vector<double> ch_all(qm);
        std::vector<bool> in_sub(qm, false);
        std::vector<int> y(cs.m);
        for (int idx = 0; idx < qm; ++idx) {
            int tmp = idx, n2 = 0;
            double ch = 1.0;
            bool ok_sub = true;
            for (int r = 0; r < cs.m; ++r) {
                y[r] = tmp % cs.q;
                tmp /= cs.q;
                if (r >= cs.sub_m && y[r] != 0) ok_sub = false;
                int yc = center_mod(y[r], cs.q);
                n2 += yc * yc;
                ch *= chi_hat_cbd(yc, cs.q, cs.eta);
            }
            for (int c = 0; c < cs.n1; ++c) {
                int xv = 0;
                for (int r = 0; r < cs.m; ++r) xv += A1[r][c] * y[r];
                int xc = center_mod(xv % cs.q, cs.q);
                n2 += xc * xc;
                ch *= chi_hat_cbd(xc, cs.q, cs.eta);
            }
            norm2_all[idx] = n2;
            ch_all[idx] = ch;
            in_sub[idx] = ok_sub;
        }

        std::vector<cd> P1_arr(qm);
        for (int idx = 0; idx < qm; ++idx) P1_arr[idx] = cd(ch_all[idx], 0.0);
        dft_md(P1_arr, cs.q, cs.m, -1);
        std::vector<double> P1(qm);
        double sum_ch2 = 0.0, sum_ch2_sub = 0.0;
        for (int idx = 0; idx < qm; ++idx) {
            P1[idx] = P1_arr[idx].real() / qm;
            sum_ch2 += ch_all[idx] * ch_all[idx];
            if (in_sub[idx]) sum_ch2_sub += ch_all[idx] * ch_all[idx];
        }

        std::vector<int> W_idx;
        for (int idx = 1; idx < qm; ++idx)
            if (in_sub[idx] && norm2_all[idx] <= cs.R2) W_idx.push_back(idx);
        int N = static_cast<int>(W_idx.size()) / 2;

        std::vector<cd> f_unw(qm, cd(0.0, 0.0));
        for (int idx : W_idx) f_unw[idx] = cd(0.5, 0.0);
        dft_md(f_unw, cs.q, cs.m, +1);

        std::vector<double> S(qm);
        double mu1 = 0.0, s_min = 1e300, s_max = -1e300;
        for (int s = 0; s < qm; ++s) {
            S[s] = f_unw[s].real();
            mu1 += P1[s] * S[s];
            s_min = std::min(s_min, S[s]);
            s_max = std::max(s_max, S[s]);
        }
        double tau = mu1;
        double tau_minus = s_min;
        double tp = 0.0;
        int fp_cnt = 0;
        for (int s = 0; s < qm; ++s) {
            if (S[s] >= tau) {
                tp += P1[s];
                fp_cnt++;
            } else if (S[s] > tau_minus) {
                tau_minus = S[s];
            }
        }
        double fp_exact = static_cast<double>(fp_cnt) / qm;

        // Compute exact rescaled moments E[(S / tau)^r] for r = 0..20 (using long double!)
        std::vector<long double> m_scaled(21, 0.0L);
        for (int s = 0; s < qm; ++s) {
            long double u = static_cast<long double>(S[s]) / static_cast<long double>(tau);
            long double p = 1.0L;
            for (int r = 0; r <= 20; ++r) {
                m_scaled[r] += p;
                p *= u;
            }
        }
        for (int r = 0; r <= 20; ++r) m_scaled[r] /= static_cast<long double>(qm);

        ofs << "  {\n";
        ofs << "    \"id\": \"" << cs.id << "\",\n";
        ofs << "    \"q\": " << cs.q << ", \"n1\": " << cs.n1 << ", \"m\": " << cs.m
            << ", \"sub_m\": " << cs.sub_m << ", \"R2\": " << cs.R2 << ", \"N\": " << N << ",\n";
        ofs << "    \"tau\": " << tau << ", \"tau_minus\": " << tau_minus
            << ", \"s_min\": " << s_min << ", \"s_max\": " << s_max << ",\n";
        ofs << "    \"tp\": " << tp << ", \"fp_exact\": " << fp_exact
            << ", \"cor42_floor\": " << (tp * tp / sum_ch2_sub)
            << ", \"glob4_floor\": " << (tp * tp / sum_ch2) << ",\n";
        ofs << "    \"m_scaled\": [";
        for (int r = 0; r <= 20; ++r) {
            ofs << static_cast<double>(m_scaled[r]) << (r < 20 ? ", " : "");
        }
        ofs << "]\n  }" << (ci + 1 < cases.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    std::cout << "Exported " << cases.size() << " exact finite-q moment sets to " << out_path << "\n";
    return 0;
}
