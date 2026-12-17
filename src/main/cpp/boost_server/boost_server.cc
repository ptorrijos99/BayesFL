// BoostAODE server for ExternalBoostAODE (BayesFL): reads a nominal training fold on stdin,
// fits bayesnet::BoostAODE with its default hyperparameters and answers posterior queries.
// Protocol: little-endian int32 d, m, c, card[d], X[m][d], y[m]; replies int32 1 when fitted.
// Then repeated: int32 q, X[q][d] -> q*c doubles; q = 0 ends.
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <bayesnet/ensembles/BoostAODE.h>

static bool readAll(void* buf, size_t n)
{
    return std::fread(buf, 1, n, stdin) == n;
}

static int32_t readInt()
{
    int32_t v;
    if (!readAll(&v, 4)) std::exit(0);
    return v;
}

int main()
{
    // One thread: BayesNet's CountingSemaphore (local patch) reads BAYESNET_MAX_THREADS
    setenv("BAYESNET_MAX_THREADS", "1", 0);
    torch::set_num_interop_threads(1);
    torch::set_num_threads(1);
    int32_t d = readInt(), m = readInt(), c = readInt();
    std::vector<int32_t> card(d);
    readAll(card.data(), 4 * (size_t)d);
    std::vector<int32_t> rows((size_t)m * d);
    readAll(rows.data(), 4 * rows.size());
    std::vector<int> y(m);
    for (int i = 0; i < m; i++) y[i] = readInt();

    // BayesNet takes the data as [features][samples]
    std::vector<std::vector<int>> X(d, std::vector<int>(m));
    for (int i = 0; i < m; i++)
        for (int a = 0; a < d; a++) X[a][i] = rows[(size_t)i * d + a];
    rows.clear();
    rows.shrink_to_fit();

    std::vector<std::string> features(d);
    std::map<std::string, std::vector<int>> states;
    for (int a = 0; a < d; a++) {
        features[a] = "f" + std::to_string(a);
        states[features[a]] = std::vector<int>(card[a]);
        std::iota(states[features[a]].begin(), states[features[a]].end(), 0);
    }
    const std::string className = "class";
    states[className] = std::vector<int>(c);
    std::iota(states[className].begin(), states[className].end(), 0);

    bayesnet::BoostAODE clf(false);   // library defaults: posteriors averaged with the boosting weights
    clf.fit(X, y, features, className, states, bayesnet::Smoothing_t::ORIGINAL);
    std::cerr << "BoostAODE fitted: " << clf.getNumberOfNodes() << " nodes, " << " notes:";
    for (const auto& n : clf.getNotes()) std::cerr << " | " << n;
    std::cerr << std::endl;

    int32_t one = 1;
    std::fwrite(&one, 4, 1, stdout);
    std::fflush(stdout);

    while (true) {
        int32_t q = readInt();
        if (q <= 0) break;
        std::vector<int32_t> t((size_t)q * d);
        readAll(t.data(), 4 * t.size());
        std::vector<std::vector<int>> Xt(d, std::vector<int>(q));
        for (int i = 0; i < q; i++)
            for (int a = 0; a < d; a++) Xt[a][i] = t[(size_t)i * d + a];
        auto proba = clf.predict_proba(Xt);   // [q][c]
        for (int i = 0; i < q; i++) {
            std::vector<double> p(c, 0.0);
            for (int k = 0; k < c && k < (int)proba[i].size(); k++) p[k] = proba[i][k];
            std::fwrite(p.data(), 8, c, stdout);
        }
        std::fflush(stdout);
    }
    return 0;
}
