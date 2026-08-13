#include "stink_gateway/http_client.hpp"

#include "stink_gateway/detail/crypto.hpp"

#include <curl/curl.h>

#include <mutex>

#include <sstream>
#include <stdexcept>

namespace stink::gateway {

namespace {

size_t write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, size * nmemb);
    return size * nmemb;
}

std::once_flag curl_once;
void curl_init_once() {
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

}  // namespace

HttpClient::HttpClient(double timeout_s) : timeout_s_(timeout_s) {
    std::call_once(curl_once, curl_init_once);
}

HttpResponse HttpClient::request(const std::string& method,
                                 const std::string& url,
                                 const std::string& body,
                                 const std::map<std::string, std::string>& headers) const {
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");

    std::string response_body;
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, static_cast<long>(timeout_s_));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, static_cast<long>(timeout_s_));
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 2L);

    struct curl_slist* hdrs = nullptr;
    for (const auto& [k, v] : headers) {
        std::string line = k + ": " + v;
        hdrs = curl_slist_append(hdrs, line.c_str());
    }
    if (hdrs) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);

    if (method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    } else {
        curl_easy_setopt(curl, CURLOPT_HTTPGET, 1L);
    }

    CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);

    if (hdrs) curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
        throw std::runtime_error(std::string("curl error: ") + curl_easy_strerror(rc));
    }

    return HttpResponse{static_cast<int>(status), std::move(response_body)};
}

HttpResponse HttpClient::get(const std::string& url,
                             const std::map<std::string, std::string>& headers) const {
    return request("GET", url, {}, headers);
}

HttpResponse HttpClient::post(const std::string& url,
                              const std::string& body,
                              const std::map<std::string, std::string>& headers) const {
    return request("POST", url, body, headers);
}

HttpResponse HttpClient::post_form(const std::string& url,
                                   const std::map<std::string, std::string>& fields,
                                   const std::map<std::string, std::string>& headers) const {
    std::ostringstream oss;
    bool first = true;
    for (const auto& [k, v] : fields) {
        if (!first) oss << '&';
        first = false;
        oss << detail::url_encode(k) << '=' << detail::url_encode(v);
    }
    auto hdrs = headers;
    if (!hdrs.count("Content-Type")) {
        hdrs["Content-Type"] = "application/x-www-form-urlencoded";
    }
    return post(url, oss.str(), hdrs);
}

}  // namespace stink::gateway
