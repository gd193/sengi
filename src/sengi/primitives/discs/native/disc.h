#pragma once
#include "builtin.h"
#include "../../../geometry/native/box_distance.h"
#include "../../../util/native/compensated.h"

namespace bvh {

CUDA_CALLABLE inline wp::vec3 disc_lower(wp::vec2 c, float r) {
    return wp::vec3(add_down(c[0], -r), add_down(c[1], -r), 0.0f);
}

CUDA_CALLABLE inline wp::vec3 disc_upper(wp::vec2 c, float r) {
    return wp::vec3(add_up(c[0], r), add_up(c[1], r), 0.0f);
}

template <typename A, typename Item>
CUDA_CALLABLE inline wp::vec3 project_disc(const wp::vec2 &query, const Item &item) {
    const auto center = lift2<A>(item.center), p = lift2<A>(query);
    const auto offset = vector_sub<A>(p, center);
    const auto delta = round_vector<wp::vec2>(offset);
    const auto scale = A::from_float(normalizing_scale(wp::max(item.radius, wp::max(wp::abs(delta)))));
    const auto scaled = vector_scale<A>(offset, scale);
    const auto radius = A::mul(A::from_float(item.radius), scale);
    const auto gap = squared_radius_gap<A>(scaled, radius);
    auto point = query;
    if (item.radius == 0.f) {
        point = item.center;
    } else if (A::sign(gap) > 0) {
        const auto length = A::sqrt(A::dot2(scaled, scaled));
        if (A::sign(scaled.y) == 0) {
            point = wp::vec2(round_value<Round::nearest>(A::add(center.x,
                A::from_float(wp::copysign(item.radius, delta[0])))), item.center[1]);
        } else if (A::sign(scaled.x) == 0) {
            point = wp::vec2(item.center[0], round_value<Round::nearest>(A::add(center.y,
                A::from_float(wp::copysign(item.radius, delta[1])))));
        } else if (A::compare(length, A::mul(A::from_float(2.0f), radius)) < 0) {
            // Recover the short displacement from the query near contact
            // using |offset| - r = gap/(|offset| + r).
            const auto displacement = A::div(gap, A::mul(A::add(length, radius), length));
            point = round_vector<wp::vec2>(vector_madd<A>(A::neg(displacement), offset, p));
        } else {
            point = round_vector<wp::vec2>(vector_madd<A>(A::div(radius, length), offset, center));
        }
    }
    const auto lower_box = disc_lower(item.center, item.radius), upper_box = disc_upper(item.center, item.radius);
    point = wp::min(wp::max(point, wp::vec2(lower_box[0], lower_box[1])),
                    wp::vec2(upper_box[0], upper_box[1]));
    // Clamping gives a projected point inside the directed bounds. Floor
    // the selected score at the singleton lower bound to preserve pruning.
    const wp::vec3 embedded(point[0], point[1], 0.f);
    const float lower = conservative_box_score(query, embedded, embedded);
    const float score = wp::max(lower, rounded_squared_distance<A>(query, point));
    return wp::vec3(point[0], point[1], score);
}

template <typename A, typename Item>
CUDA_CALLABLE inline bool disc_intersects(const Item &item, const wp::vec3 &lo, const wp::vec3 &hi) {
    const auto point = wp::min(wp::max(item.center, wp::vec2(lo[0], lo[1])), wp::vec2(hi[0], hi[1]));
    const auto offset = vector_sub<A>(lift2<A>(point), lift2<A>(item.center));
    const auto delta = round_vector<wp::vec2>(offset);
    const auto scale = A::from_float(normalizing_scale(wp::max(item.radius, wp::max(wp::abs(delta)))));
    return A::sign(squared_radius_gap<A>(vector_scale<A>(offset, scale),
                                        A::mul(A::from_float(item.radius), scale))) <= 0;
}

template <typename A, typename Ray, typename Item>
CUDA_CALLABLE inline wp::vec2 disc_crossing(const Ray &ray, const Item &item,
                                           float minimum, float maximum, bool store_times) {
    const auto unscaled = vector_sub<A>(lift2<A>(ray.origin), lift2<A>(item.center));
    const auto delta = round_vector<wp::vec2>(unscaled);
    const auto spatial = A::from_float(normalizing_scale(wp::max(item.radius, wp::max(wp::abs(delta)))));
    const auto speed = A::from_float(normalizing_scale(wp::max(wp::abs(ray.direction))));
    const auto offset = vector_scale<A>(unscaled, spatial);
    const auto direction = vector_scale<A>(lift2<A>(ray.direction), speed);
    const auto radius = A::mul(A::from_float(item.radius), spatial);

    // Scaling preserves the sign. Use the same signed quadratic for the
    // line discriminant and closed interval endpoint tests in both modes.
    const auto disc = line_radius_discriminant<A>(offset, direction, radius);
    if (A::sign(disc) < 0)
        return wp::vec2(0.f);

    const auto endpoint = [&](float t) {
        const auto parameter = A::mul(A::div(A::from_float(t), speed), spatial);
        const auto point = vector_madd<A>(parameter, direction, offset);
        if (A::sign(squared_radius_gap<A>(point, radius)) <= 0)
            return 0;
        return A::sign(A::dot2(point, direction)) < 0 ? -1 : 1;
    };
    if (wp::isfinite(minimum)) {
        const int start = endpoint(minimum);
        if (start == 0)
            return wp::vec2(minimum, 1.f);
        if (start > 0 || minimum == maximum)
            return wp::vec2(0.f);
    }
    if (wp::isfinite(maximum) && endpoint(maximum) < 0)
        return wp::vec2(0.f);
    if (!store_times)
        return wp::vec2(0.f, 1.f);

    const auto b = A::dot2(offset, direction), root = A::sqrt(disc);
    // Rationalize the entering root when subtracting close positive
    // terms. The root and quotient inherit their scalar bounds.
    const auto time = A::sign(disc) > 0 && A::sign(b) < 0
        ? A::div(squared_radius_gap<A>(offset, radius), A::sub(root, b))
        : A::div(A::sub(A::neg(b), root), A::dot2(direction, direction));
    const float entry = round_value<Round::nearest>(A::mul(A::div(time, spatial), speed));
    if (!wp::isfinite(entry))
        return wp::vec2(entry, -1.f);
    return wp::vec2(wp::min(wp::max(entry, minimum), maximum), 1.f);
}

} // namespace bvh
