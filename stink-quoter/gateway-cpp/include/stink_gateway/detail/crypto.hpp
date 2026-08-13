#pragma once

#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace stink::gateway::detail {

inline std::vector<unsigned char> sha256(const std::string& data) {
    std::vector<unsigned char> out(SHA256_DIGEST_LENGTH);
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx, data.data(), data.size()) != 1 ||
        EVP_DigestFinal_ex(ctx, out.data(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA256 failed");
    }
    EVP_MD_CTX_free(ctx);
    return out;
}

inline std::vector<unsigned char> hmac_sha512(
    const unsigned char* key, std::size_t key_len, const unsigned char* data, std::size_t data_len) {
    std::vector<unsigned char> out(EVP_MAX_MD_SIZE);
    unsigned int out_len = 0;
    if (!HMAC(EVP_sha512(), key, static_cast<int>(key_len), data, data_len, out.data(), &out_len)) {
        throw std::runtime_error("HMAC-SHA512 failed");
    }
    out.resize(out_len);
    return out;
}

inline std::vector<unsigned char> base64_decode(const std::string& in) {
    std::vector<unsigned char> out((in.size() * 3) / 4 + 4);
    int len = EVP_DecodeBlock(out.data(),
                              reinterpret_cast<const unsigned char*>(in.data()),
                              static_cast<int>(in.size()));
    if (len < 0) throw std::runtime_error("base64 decode failed");
    std::size_t pad = 0;
    if (!in.empty() && in.back() == '=') pad++;
    if (in.size() > 1 && in[in.size() - 2] == '=') pad++;
    out.resize(static_cast<std::size_t>(len) - pad);
    return out;
}

inline std::string base64_encode(const unsigned char* data, std::size_t len) {
    std::string out(((len + 2) / 3) * 4 + 1, '\0');
    int n = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(out.data()), data, static_cast<int>(len));
    if (n < 0) throw std::runtime_error("base64 encode failed");
    out.resize(static_cast<std::size_t>(n));
    return out;
}

inline std::string url_encode(const std::string& value) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(value.size() * 3);
    for (unsigned char c : value) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0x0F]);
        }
    }
    return out;
}

}  // namespace stink::gateway::detail
