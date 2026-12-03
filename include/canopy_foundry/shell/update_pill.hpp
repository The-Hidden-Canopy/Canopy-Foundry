#pragma once

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace canopy_foundry::shell {

// No parser, URL, fetcher, or mutable persisted state: the release publisher
// verification boundary must explicitly admit this typed value in process.
// The current standalone shell has no such transport and leaves it absent.
enum class ReleasePublication {
    Unknown,
    Candidate,
    PublisherApprovedPublished,
    Withdrawn,
    Superseded,
};

struct VerifiedReleaseStatus {
    std::string product;
    std::string platform;
    std::string channel;
    std::string version;
    ReleasePublication publication{ReleasePublication::Unknown};
    std::chrono::system_clock::time_point verified_at{};
};

struct InstalledReleaseIdentity {
    std::string product;
    std::string platform;
    std::string channel;
    std::string version;
};

inline constexpr std::string_view kFoundryDownloadRoute =
    "https://thehiddencanopy.com/downloads.html#canopy-foundry";

inline std::optional<std::array<std::uint32_t, 4>> parse_release_version(std::string_view value) {
    if (value.empty() || value.size() > 43) return std::nullopt;
    std::array<std::uint32_t, 4> result{};
    unsigned count = 0;
    while (!value.empty()) {
        if (count == result.size()) return std::nullopt;
        const auto dot = value.find('.');
        const auto part = value.substr(0, dot);
        if (part.empty() || (part.size() > 1 && part.front() == '0')) return std::nullopt;
        const auto* begin = part.data();
        const auto* end = begin + part.size();
        const auto parsed = std::from_chars(begin, end, result[count]);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
        ++count;
        if (dot == std::string_view::npos) break;
        value.remove_prefix(dot + 1);
        if (value.empty()) return std::nullopt;
    }
    if (count < 3) return std::nullopt;
    return result;
}

inline bool update_pill_visible(
    const InstalledReleaseIdentity& installed,
    const std::optional<VerifiedReleaseStatus>& release,
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now()
) {
    if (!release || installed.product != "canopy-foundry" || installed.platform.empty() ||
        installed.channel.empty() || installed.product != release->product ||
        installed.platform != release->platform || installed.channel != release->channel ||
        release->publication != ReleasePublication::PublisherApprovedPublished ||
        release->verified_at > now || release->verified_at < now - std::chrono::hours(24))
        return false;
    const auto current = parse_release_version(installed.version);
    const auto latest = parse_release_version(release->version);
    return current && latest && *latest > *current;
}

}  // namespace canopy_foundry::shell
