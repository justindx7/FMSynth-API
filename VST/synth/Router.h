#pragma once
#include <array>
#include <vector>

class Router {
    public:
    struct Connection {
        size_t source;
        size_t destination;
    };
    struct Algorithm {
        size_t num_connections;
        std::array<Connection, 8> routing;
        std::array<bool,6> is_carrier;
    };

    static constexpr Algorithm algo6{
        3,
        {{ {1, 0}, {3, 2}, {5, 4},}}, 
        {true,false,false,false,false,false,}
    };
};

