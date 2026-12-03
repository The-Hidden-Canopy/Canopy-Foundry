#include "canopy_foundry/shell/update_pill.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <chrono>
#include <optional>

using namespace canopy_foundry::shell;
int main() {
    using namespace std::chrono;
    const auto now = system_clock::time_point(hours(1000000));
    InstalledReleaseIdentity installed{"canopy-foundry","windows-x64","stable","1.9.0"};
    VerifiedReleaseStatus release{"canopy-foundry","windows-x64","stable","1.10.0",ReleasePublication::PublisherApprovedPublished,now};
    assert(!update_pill_visible(installed, std::nullopt, now));
    assert(update_pill_visible(installed, release, now));
    auto candidate = release; candidate.verified_at = now - hours(24);
    assert(update_pill_visible(installed,candidate,now));
    candidate.verified_at -= seconds(1);
    assert(!update_pill_visible(installed,candidate,now));
    candidate.verified_at = now + seconds(1);
    assert(!update_pill_visible(installed,candidate,now));
    candidate = release; candidate.platform = "linux-x64";
    assert(!update_pill_visible(installed,candidate,now));
    candidate = release; candidate.product = "another-product";
    assert(!update_pill_visible(installed,candidate,now));
    candidate = release; candidate.channel = "beta";
    assert(!update_pill_visible(installed,candidate,now));
    for (auto invalid : {ReleasePublication::Unknown,ReleasePublication::Candidate,
                         ReleasePublication::Superseded,ReleasePublication::Withdrawn}) {
        candidate = release; candidate.publication = invalid;
        assert(!update_pill_visible(installed,candidate,now));
    }
    for (const auto* v : {"", "1.9.0", "1.9.0.0", "1.8.9", "1.10.0-rc1",
                          "1.10.0+123", "1.01.0", "1.10.", "1.10.0.0.1",
                          "v1.10.0", "1.4294967296.0", "1.10", "1.+10.0"}) {
        candidate = release; candidate.version = v;
        assert(!update_pill_visible(installed,candidate,now));
    }
    candidate = release; candidate.version = "1.9.0.1";
    assert(update_pill_visible(installed,candidate,now));
    auto unknown = installed; unknown.version = "";
    assert(!update_pill_visible(unknown,release,now));
    unknown = installed; unknown.version = "1.9.0-dev";
    assert(!update_pill_visible(unknown,release,now));
    assert(kFoundryDownloadRoute == "https://thehiddencanopy.com/downloads.html#canopy-foundry");
}
