// Standalone triangle reference. No Sengi, Warp, accelerator or timing dependencies.
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/intersections.h>
#include <CGAL/squared_distance_3.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <vector>

using K = CGAL::Exact_predicates_exact_constructions_kernel;
using P = K::Point_3;
using V = K::Vector_3;
using T = K::Triangle_3;
using F = K::FT;
using Face = std::array<int, 3>;
using std::cout;

template <class A> A read() {
    A a;
    std::cin.read(reinterpret_cast<char *>(&a), sizeof(a));
    return a;
}
P point() {
    auto xyz = read<std::array<float, 3>>();
    return P(double(xyz[0]), double(xyz[1]), double(xyz[2]));
}
double value(const F &x) { return CGAL::to_double(CGAL::exact(x)); }
float single(const F &x) { return float(CGAL::to_double(x)); }

// The exact reference and a separate binary32 rounding witness use the same
// top-left convention. Evaluate signs exactly even on rounded coordinates.
struct Ray {
    P o;
    V d;
    int z = 0;
    Ray(P origin, V direction) : o(origin), d(direction) {
        for (int i = 1; i < 3; i++)
            if (CGAL::abs(d[i]) > CGAL::abs(d[z]))
                z = i;
        if (d[z] == 0)
            throw std::invalid_argument("zero direction");
    }
    bool inside(const T &t, bool half, bool rounded) const {
        int x = (z + 1) % 3, y = (z + 2) % 3;
        auto project = [&](const P &p, int i) -> F {
            if (rounded) {
                float a = single(p[i]) - single(o[i]), b = single(p[z]) - single(o[z]);
                return F(double(std::fma(-single(d[i]) / single(d[z]), b, a)));
            }
            return p[i] - o[i] - (p[z] - o[z]) * d[i] / d[z];
        };
        K::Point_2 a[3];
        for (int i = 0; i < 3; i++)
            a[i] = {project(t[i], x), project(t[i], y)};
        auto area = CGAL::orientation(a[0], a[1], a[2]);
        if (area == CGAL::COLLINEAR)
            return false;
        for (int i = 0; i < 3; i++) {
            const auto &u = a[i], &v = a[(i + 1) % 3];
            auto side = CGAL::orientation(u, v, K::Point_2(0, 0));
            if (side == area)
                continue;
            if (side != CGAL::COLLINEAR)
                return false;
            if (half &&
                ((v.y() > u.y() || (v.y() == u.y() && v.x() < u.x())) != (area == CGAL::LEFT_TURN)))
                return false;
        }
        return true;
    }
};

using Mesh = std::vector<T>;
void crossings(const Mesh &mesh) {
    P origin = point();
    Ray ray(origin, point() - CGAL::ORIGIN);
    float lo = read<float>(), hi = read<float>();
    int exclude = read<int>(), half = read<int>();
    // Closed interval, unnormalised direction, no isolated coplanar event.
    cout << "[";
    bool first = true;
    for (int id = 0; id < int(mesh.size()); ++id) {
        if (id == exclude)
            continue;
        const T &t = mesh[id];
        bool rounded = ray.inside(t, half, true);
        if (!rounded && !CGAL::do_intersect(K::Line_3(origin, ray.d), t))
            continue;
        V normal = CGAL::cross_product(t[1] - t[0], t[2] - t[0]);
        F velocity = normal * ray.d;
        if (velocity == 0)
            continue;
        F time = (normal * (t[0] - origin)) / velocity;
        if ((std::isfinite(lo) && time < double(lo)) || (std::isfinite(hi) && time > double(hi)))
            continue;
        bool exact = ray.inside(t, half, false);
        if (!exact && !rounded)
            continue;
        if (!first)
            cout << ",";
        first = false;
        cout << "[" << id << "," << value(time) << "," << exact << "," << rounded << "]";
    }
    cout << "]";
}

int classify(const Mesh &mesh, const P &q) {
    // Use a non-axis-aligned ray independent of the production +X predicate.
    Ray r(q, V(13, 17, 23));
    int parity = 0;
    for (const T &t : mesh) {
        if (!CGAL::do_intersect(K::Ray_3(q, r.d), t))
            continue;
        if (t.has_on(q))
            return 0;
        parity ^= r.inside(t, true, false);
    }
    return parity ? -1 : 1;
}

void boxes(const Mesh &mesh) {
    P a = point(), b = point();
    K::Iso_cuboid_3 box(a, b);
    bool overlaps = false;
    int count = 0;
    for (const T &t : mesh) {
        bool hit = true;
        for (int j = 0; j < 3; j++)
            if (std::max({t[0][j], t[1][j], t[2][j]}) < a[j] ||
                std::min({t[0][j], t[1][j], t[2][j]}) > b[j])
                hit = false;
        if (hit) {
            overlaps = true;
            count += CGAL::do_intersect(box, t);
        }
    }
    cout << "[" << overlaps << "," << count << "," << (count ? 0 : -classify(mesh, a)) << "]";
}

struct Candidate {
    F score;
    int id;
    P projected;
};
// Keep the first k scores and all exact ties at the cutoff. Avoid retaining
// lazy exact constructions for every triangle on high resolution meshes.
template <class Geometry>
void consider(std::vector<Candidate> &items, int k, const F &score, int id, const Geometry &g,
              const P &q) {
    if (int(items.size()) >= k && score > items[k - 1].score)
        return;
    auto it = std::upper_bound(items.begin(), items.end(), score,
                               [](const F &s, const Candidate &c) { return s < c.score; });
    items.insert(it, {score, id, K().construct_projected_point_3_object()(g, q)});
    while (int(items.size()) > k && items.back().score > items[k - 1].score)
        items.pop_back();
}
void nearest(const std::vector<Candidate> &items) {
    cout << "[";
    for (size_t i = 0; i < items.size(); i++) {
        const auto &c = items[i];
        if (i)
            cout << ",";
        // Decide mandatory membership before converting the distance to double.
        bool before_cutoff = c.score < items.back().score;
        cout << "[" << c.id << "," << std::sqrt(value(c.score)) << "," << before_cutoff;
        for (int j = 0; j < 3; j++)
            cout << "," << value(c.projected[j]);
        cout << "]";
    }
    cout << "]";
}

void distances(const Mesh &mesh, bool ball) {
    P q = point();
    float r = read<float>();
    int k = read<int>();
    F cap = std::isfinite(r) ? F(double(r)) * F(double(r)) : F(0);
    std::vector<Candidate> items;
    // The alternate counts only model rounding at exactly representable vertex
    // projections. Never infer an error budget for a general projection.
    int count[3] = {}, weight[3] = {};
    for (int i = 0; i < int(mesh.size()); i++) {
        const auto &t = mesh[i];
        auto s = CGAL::squared_distance(q, t);
        bool in = !std::isfinite(r) || s <= cap;
        if (!ball) {
            if (in)
                consider(items, k, s, i, t, q);
            continue;
        }
        bool admitted[3] = {in, in, in};
        for (int j = 0; j < 3; j++)
            if (s == CGAL::squared_distance(q, t[j])) {
                float x = single(q.x()) - single(t[j].x()), y = single(q.y()) - single(t[j].y()),
                      z = single(q.z()) - single(t[j].z());
                admitted[1] = std::fma(z, z, std::fma(x, x, y * y)) <= r * r;
                admitted[2] = float(value(s)) <= r * r;
                break;
            }
        for (int j = 0; j < 3; j++)
            if (admitted[j]) {
                ++count[j];
                weight[j] += 1 + i % 13;
            }
    }
    if (!ball)
        return nearest(items);
    cout << "[";
    for (int j = 0; j < 3; j++)
        cout << (j ? "," : "") << "[" << count[j] << "," << weight[j] << "]";
    cout << "]";
}

struct Edge {
    int a, b, first, second = -1;
};
std::vector<Edge> edges(const std::vector<Face> &faces) {
    std::map<std::pair<int, int>, int> ids;
    std::vector<Edge> result;
    for (int i = 0; i < int(faces.size()); i++)
        for (int j = 0; j < 3; j++) {
            auto key = std::minmax(faces[i][j], faces[i][(j + 1) % 3]);
            auto [it, inserted] = ids.emplace(key, result.size());
            if (inserted)
                result.push_back({key.first, key.second, i});
            else {
                auto &e = result[it->second];
                if (e.second >= 0)
                    throw std::invalid_argument("nonmanifold edge");
                e.second = i;
            }
        }
    return result;
}
void silhouette(const Mesh &mesh, const std::vector<P> &vertices,
                const std::vector<Edge> &features) {
    P q = point();
    float r = read<float>();
    std::vector<CGAL::Orientation> side;
    for (auto &t : mesh)
        side.push_back(CGAL::orientation(t[0], t[1], t[2], q));
    std::vector<Candidate> items;
    for (int i = 0; i < int(features.size()); i++) {
        auto e = features[i];
        if (e.second >= 0 && side[e.first] != CGAL::COPLANAR && side[e.first] == side[e.second])
            continue;
        K::Segment_3 segment(vertices[e.a], vertices[e.b]);
        F s = CGAL::squared_distance(q, segment);
        if (s <= F(double(r)) * F(double(r)))
            consider(items, 1, s, i, segment, q);
    }
    nearest(items);
}

// For unit Robin coefficient minimize d^3/(d^2-h) over reachable
// distances. The only interior minimum is at d^2=3h. The geometric
// inputs are exact, the stationary point and objective are binary64.
void robin(const Mesh &mesh) {
    P q = point();
    double best = read<float>();
    for (auto &t : mesh) {
        F near2 = CGAL::squared_distance(q, t);
        if (near2 >= F(best) * F(best))
            continue;
        double h = std::sqrt(value(CGAL::squared_distance(q, t.supporting_plane())));
        double far2 =
            value(std::max({CGAL::squared_distance(q, t[0]), CGAL::squared_distance(q, t[1]),
                            CGAL::squared_distance(q, t[2])}));
        if (far2 <= h)
            continue;
        double d2 = std::clamp(3 * h, value(near2), far2);
        if (d2 == 0)
            best = 0;
        else if (d2 > h)
            best = std::min(best, std::sqrt(d2) * d2 / (d2 - h));
    }
    cout << best;
}

int main(int argc, char **argv) try {
    if (argc != 2)
        return 2;
    std::cin.exceptions(std::ios::badbit | std::ios::failbit);
    cout << std::setprecision(17);
    std::string mode = argv[1];
    int n = read<int>(), m = read<int>(), rows = read<int>();
    std::vector<P> vertices;
    std::vector<Face> faces;
    Mesh mesh;
    for (int i = 0; i < n; i++)
        vertices.push_back(point());
    for (int i = 0; i < m; i++) {
        auto f = read<Face>();
        faces.push_back(f);
        mesh.emplace_back(vertices.at(f[0]), vertices.at(f[1]), vertices.at(f[2]));
        if (mesh.back().is_degenerate())
            throw std::invalid_argument("degenerate triangle");
    }
    auto features = mode == "silhouette" ? edges(faces) : std::vector<Edge>{};
    for (int i = 0; i < rows; i++) {
        if (mode == "ray")
            crossings(mesh);
        else if (mode == "box")
            boxes(mesh);
        else if (mode == "classify")
            cout << classify(mesh, point());
        else if (mode == "nearest" || mode == "ball")
            distances(mesh, mode == "ball");
        else if (mode == "robin")
            robin(mesh);
        else if (mode == "silhouette")
            silhouette(mesh, vertices, features);
        else
            throw std::invalid_argument("unknown operation");
        cout << "\n";
    }
    if (std::cin.peek() != EOF)
        return 2;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
