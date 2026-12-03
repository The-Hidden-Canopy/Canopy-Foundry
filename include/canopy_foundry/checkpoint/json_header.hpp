#pragma once

#include <cstddef>
#include <cstdint>
#include <ios>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace canopy_foundry::checkpoint {

// A SafeTensors header is a JSON object. Refuse ambiguous duplicate keys at
// every object depth, including metadata and tensor descriptors. The limits
// bound validation work in addition to the caller's header byte limit.
class UniqueHeaderSax final : public nlohmann::json_sax<nlohmann::json> {
public:
    using Json = nlohmann::json;
    using string_t = Json::string_t;
    using binary_t = Json::binary_t;
    using number_integer_t = Json::number_integer_t;
    using number_unsigned_t = Json::number_unsigned_t;
    using number_float_t = Json::number_float_t;

    bool null() override { return in_container(); }
    bool boolean(bool) override { return in_container(); }
    bool number_integer(number_integer_t) override { return in_container(); }
    bool number_unsigned(number_unsigned_t) override { return in_container(); }
    bool number_float(number_float_t, const string_t&) override { return in_container(); }
    bool string(string_t&) override { return in_container(); }
    bool binary(binary_t&) override { return false; }

    bool start_object(std::size_t) override {
        if (depth_ >= kMaxDepth) return false;
        if (depth_ == 0) {
            if (root_seen_) return false;
            root_seen_ = true;
        }
        ++depth_;
        objects_.emplace_back();
        return true;
    }
    bool key(string_t& name) override {
        if (objects_.empty() || keys_ >= kMaxKeys || name.size() > kMaxKeyBytes - key_bytes_) return false;
        ++keys_;
        key_bytes_ += name.size();
        return objects_.back().insert(name).second;
    }
    bool end_object() override {
        if (objects_.empty() || depth_ == 0) return false;
        objects_.pop_back();
        --depth_;
        return true;
    }
    bool start_array(std::size_t) override {
        if (depth_ == 0 || depth_ >= kMaxDepth) return false;
        ++depth_;
        return true;
    }
    bool end_array() override {
        if (depth_ == 0) return false;
        --depth_;
        return true;
    }
    bool parse_error(std::size_t, const std::string&, const Json::exception&) override { return false; }
    [[nodiscard]] bool complete() const noexcept { return root_seen_ && depth_ == 0 && objects_.empty(); }

private:
    [[nodiscard]] bool in_container() const noexcept { return depth_ != 0; }
    static constexpr std::size_t kMaxDepth = 64U;
    static constexpr std::size_t kMaxKeys = 1'000'000U;
    static constexpr std::size_t kMaxKeyBytes = 64U * 1024U * 1024U;
    std::size_t depth_ = 0;
    std::size_t keys_ = 0;
    std::size_t key_bytes_ = 0;
    bool root_seen_ = false;
    std::vector<std::set<std::string>> objects_;
};

template <typename Input>
[[nodiscard]] bool unique_header_json(Input& input) {
    UniqueHeaderSax sax;
    return nlohmann::json::sax_parse(input, &sax) && sax.complete();
}

// Offsets are relative to the payload, not the file. Do all bounds checks
// before converting them to signed stream positions or seeking.
[[nodiscard]] inline bool valid_tensor_span(const std::vector<std::uint64_t>& offsets,
                                             std::uint64_t expected_bytes,
                                             std::uint64_t data_base,
                                             std::uint64_t file_bytes) noexcept {
    const auto max_seek = static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
    const auto max_read = static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
    return offsets.size() == 2U && offsets[1] >= offsets[0] &&
           offsets[1] - offsets[0] == expected_bytes && expected_bytes <= max_read &&
           data_base <= file_bytes && offsets[1] <= file_bytes - data_base &&
           data_base <= max_seek && offsets[1] <= max_seek - data_base;
}

} // namespace canopy_foundry::checkpoint
