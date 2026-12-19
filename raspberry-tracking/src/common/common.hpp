#ifndef COMMON_HPP
#define COMMON_HPP

struct BBox {
    float x1, y1, x2, y2;
    float cx() const { return (x1 + x2) / 2.f; }
    float cy() const { return (y1 + y2) / 2.f; }
    float w()  const { return x2 - x1; }
    float h()  const { return y2 - y1; }
};

#endif