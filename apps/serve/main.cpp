// qwengine-linux-serve: OpenAI-compatible HTTP server over the HIP engine.
#include "qwr/version.h"

#include "serve/app_support.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <ctime>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace {

using json = nlohmann::json;

std::atomic<httplib::Server*> g_server{nullptr};

void handle_signal(int) {
    if (httplib::Server* server = g_server.load(); server != nullptr) { server->stop(); }
}

std::string last_user_content(const json& body) {
    if (!body.contains("messages") || !body["messages"].is_array()) { return {}; }
    for (auto it = body["messages"].rbegin(); it != body["messages"].rend(); ++it) {
        if (!it->is_object()) { continue; }
        if (it->value("role", "") != "user") { continue; }
        const auto& content = (*it)["content"];
        if (content.is_string()) { return content.get<std::string>(); }
        if (content.is_array()) {
            std::string text;
            for (const auto& part : content) {
                if (part.is_object() && part.value("type", "") == "text") {
                    text += part.value("text", "");
                }
            }
            return text;
        }
    }
    return {};
}

json model_object(const std::string& model_id) {
    return json{
        {"id", model_id},
        {"object", "model"},
        {"created", static_cast<std::int64_t>(std::time(nullptr))},
        {"owned_by", "qwr"},
    };
}

json chat_completion(const json& request, const std::string& model_id) {
    const std::string prompt = last_user_content(request);
    std::string content = "qwengine-linux stub engine: HTTP path is live, HIP engine not attached.";
    if (!prompt.empty()) { content += " (echo: " + prompt.substr(0, 256) + ")"; }
    return json{
        {"id", "chatcmpl-stub"},
        {"object", "chat.completion"},
        {"created", static_cast<std::int64_t>(std::time(nullptr))},
        {"model", model_id},
        {"choices",
         json::array({json{
             {"index", 0},
             {"message", json{{"role", "assistant"}, {"content", content}}},
             {"finish_reason", "stop"},
         }})},
        {"usage",
         json{{"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0}}},
    };
}

void register_routes(httplib::Server& server, const std::string& model_id) {
    server.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.status = 200;
        res.set_content(json{{"status", "ok"}, {"engine", "stub"}, {"arch", QWR_TARGET_ARCH}}.dump(),
                        "application/json");
    });

    server.Get("/v1/models", [model_id](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            json{{"object", "list"}, {"data", json::array({model_object(model_id)})}}.dump(),
            "application/json");
    });

    server.Get(R"(/v1/models/(.+))",
               [model_id](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   if (id != model_id) {
                       res.status = 404;
                       res.set_content(json{{"error", json{{"message", "model not found"},
                                                            {"type", "invalid_request_error"},
                                                            {"code", "model_not_found"}}}}
                                           .dump(),
                                       "application/json");
                       return;
                   }
                   res.set_content(model_object(model_id).dump(), "application/json");
               });

    server.Post("/v1/chat/completions",
                [model_id](const httplib::Request& req, httplib::Response& res) {
                    json body;
                    try {
                        body = json::parse(req.body);
                    } catch (const std::exception&) {
                        res.status = 400;
                        res.set_content(
                            json{{"error", json{{"message", "request body is not valid JSON"},
                                                 {"type", "invalid_request_error"}}}}
                                .dump(),
                            "application/json");
                        return;
                    }
                    const std::string requested_model = body.value("model", model_id);
                    if (requested_model != model_id) {
                        res.status = 404;
                        res.set_content(json{{"error", json{{"message", "model not found"},
                                                             {"type", "invalid_request_error"},
                                                             {"code", "model_not_found"}}}}
                                            .dump(),
                                        "application/json");
                        return;
                    }
                    res.set_content(chat_completion(body, model_id).dump(), "application/json");
                });

    server.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    });
    server.set_default_headers({{"Access-Control-Allow-Origin", "*"}});
}

bool wait_until_ready(httplib::Server& server, int port, std::chrono::milliseconds limit) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(0, 200000);  // 200 ms
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto res = client.Get("/health"); res && res->status == 200) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    (void)server;
    return false;
}

int selftest_http(const std::string& model_id) {
    std::cout << "[selftest-http]\n";
    httplib::Server server;
    register_routes(server, model_id);
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        std::cerr << "FAIL: cannot bind 127.0.0.1:0\n";
        return 1;
    }
    std::thread worker([&server] { server.listen_after_bind(); });

    int failures = 0;
    const auto fail = [&failures](const char* what) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    };

    if (!wait_until_ready(server, port, std::chrono::seconds(5))) {
        fail("server did not become ready");
    } else {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(5, 0);

        if (auto res = client.Get("/health"); !res || res->status != 200) {
            fail("GET /health");
        } else {
            const auto body = json::parse(res->body);
            if (body.value("status", "") != "ok") { fail("GET /health body"); }
            std::cout << "  GET /health             200 " << res->body << '\n';
        }

        if (auto res = client.Get("/v1/models"); !res || res->status != 200) {
            fail("GET /v1/models");
        } else {
            const auto body = json::parse(res->body);
            if (body["data"].size() != 1 || body["data"][0].value("id", "") != model_id) {
                fail("GET /v1/models body");
            }
            std::cout << "  GET /v1/models          200 (1 model)\n";
        }

        const json request{
            {"model", model_id},
            {"messages", json::array({json{{"role", "user"}, {"content", "ping"}}})},
            {"max_tokens", 16},
        };
        if (auto res = client.Post("/v1/chat/completions", request.dump(), "application/json");
            !res || res->status != 200) {
            fail("POST /v1/chat/completions");
        } else {
            const auto body = json::parse(res->body);
            if (body["choices"][0]["message"].value("role", "") != "assistant") {
                fail("POST /v1/chat/completions body");
            }
            std::cout << "  POST /v1/chat/completions 200 (stub completion)\n";
        }

        if (auto res = client.Get("/v1/models/does-not-exist"); !res || res->status != 404) {
            fail("GET /v1/models/<unknown> should be 404");
        } else {
            std::cout << "  GET /v1/models/unknown   404\n";
        }
    }

    server.stop();
    worker.join();
    std::cout << (failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}

void print_usage(const char* argv0) {
    std::cout << "usage: " << argv0 << " [engine/model flags] [--host H] [--port N]"
              << " [--model-id ID] [--selftest-http] [--version]\n"
              << "\nReal OpenAI-compatible server over the HIP engine (Qwen4-35B-A3B).\n"
              << "  --selftest-http  run the protocol-only loopback test (no engine)\n"
              << qwr::serve::serve_usage_text(argv0);
}

std::atomic<qwr::serve::HttpServer*> g_real_server{nullptr};
void handle_real_signal(int) {
    if (qwr::serve::HttpServer* server = g_real_server.load(); server != nullptr) {
        server->stop();
    }
}

} // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    bool version  = false;
    bool help     = false;
    std::string model_id = "qwen4-35b-a3b";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--selftest-http") {
            selftest = true;
        } else if (arg == "--version" || arg == "-V") {
            version = true;
        } else if (arg == "--help" || arg == "-h") {
            help = true;
        } else if (arg == "--model-id" && i + 1 < argc) {
            model_id = argv[++i];
        }
    }

    if (version) {
        std::cout << QWR_PRODUCT_NAME << "-serve " << QWR_VERSION_STRING << " (HIP "
                  << QWR_TARGET_ARCH << ", GGUF/EXL3, Linux)\n";
        if (!selftest) { return 0; }
    }
    if (help) {
        print_usage(argv[0]);
        return 0;
    }
    if (selftest) { return selftest_http(model_id); }

    try {
        qwr::serve::ServeOptions options = qwr::serve::parse_serve_options(argc, argv);
        bool port_given = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--port") port_given = true;
        }
        if (!port_given) options.port = 8092;  // 8091 belongs to the user's llama-server
        auto logger = qwr::serve::make_logger("serve", options.log_level);
        qwr::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            std::cerr << "error: cannot bind " << options.host << ':' << options.port << '\n';
            return 1;
        }
        logger->info("loading the engine...");
        qwr::serve::GenerationService service(options);
        service.warmup();
        server.attach(service);
        g_real_server.store(&server);
        std::signal(SIGINT, handle_real_signal);
        std::signal(SIGTERM, handle_real_signal);
        logger->info("listening on http://{}:{}/v1", options.host, options.port);
        const bool ok = server.listen();
        g_real_server.store(nullptr);
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        print_usage(argv[0]);
        return 1;
    }
}
