#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

struct MemoryEntry {
    uint64_t id = 0;
    std::string text;
};

// Armazenamento local de notas escolhidas explicitamente pelo usuário.
// Por padrão usa ~/.luna/memories.jsonl; LUNA_MEMORY_FILE pode sobrescrever.
class MemoryStore {
public:
    explicit MemoryStore(std::string path = {});

    const std::string& path() const { return path_; }
    bool load(std::string* error = nullptr);
    bool add(const std::string& text, uint64_t* id = nullptr, std::string* error = nullptr);
    bool erase(uint64_t id, std::string* error = nullptr);
    bool clear(std::string* error = nullptr);
    const std::vector<MemoryEntry>& entries() const { return entries_; }

    // Retorna as notas mais relevantes por sobreposição lexical, em ordem decrescente.
    std::vector<MemoryEntry> recall(const std::string& query, size_t limit = 3) const;

    static std::string default_path();

private:
    std::string path_;
    std::vector<MemoryEntry> entries_;
    uint64_t next_id_ = 1;

    bool write_all(std::string* error);
};

} // namespace luna
