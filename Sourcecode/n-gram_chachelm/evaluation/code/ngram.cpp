#include "ngram.h"
#include <stdexcept>
#include <cstdlib>
#include <cerrno>
#include <limits>

namespace
{
    typedef map<string, float> TokenMap;
    typedef map<string, TokenMap> ContextMap;

    // Parse a numeric ARPA field without silently treating bad input as zero.
    float ReadLog10(const string& value, bool probability)
    {
        char* end = NULL;
        errno = 0;
        double x = strtod(value.c_str(), &end);
        if (end == value.c_str() || *end != '\0' || errno == ERANGE ||
            x != x || x == numeric_limits<double>::infinity() ||
            x == -numeric_limits<double>::infinity() ||
            (probability && x > 0.0))
        {
            throw runtime_error("Invalid ARPA log10 field: " + value);
        }
        double result = x * LOG_2_10;
        if (result > numeric_limits<float>::max() ||
            result < -numeric_limits<float>::max())
            throw runtime_error("ARPA log value out of range: " + value);
        return static_cast<float>(result);
    }

    string Trim(const string& value)
    {
        size_t first = value.find_first_not_of(" \t\r\n");
        if (first == string::npos) return "";
        return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
    }

    float CheckedLogProbability(float logp)
    {
        // Do not hide an invalid model or an incorrect backoff calculation.
        if (logp != logp || logp > 0.0f ||
            logp == -numeric_limits<float>::infinity())
            throw runtime_error("Invalid computed n-gram log2 probability");
        return logp;
    }
}

Ngram::Ngram(const string& ngramFile, const int order, const int beam_size)
    : m_unk_prob(-10.0f), m_order(order), m_beam_size(beam_size)
{
    if (beam_size <= 0) throw invalid_argument("Beam size must be positive");
    Load(ngramFile, order);
}

Ngram::Ngram(const string& ngramFile, const int order)
    : m_unk_prob(-10.0f), m_order(order), m_beam_size(0)
{
    Load(ngramFile, order);
}

void Ngram::Load(const string& ngramFile, int order)
{
    if (order <= 0) throw invalid_argument("N-gram order must be positive");
    ifstream fin(ngramFile.c_str());
    if (!fin) throw runtime_error("Cannot open language model: " + ngramFile);

    m_ngrams_map.clear();
    m_ngrams_map.resize(order);
    m_backoff_weights.clear();
    vector<size_t> loaded(order, 0);
    int n = 0;
    bool saw_data = false, saw_end = false;
    string line;

    cout << "=================================================" << endl;
    cout << "Reading ngrams..." << endl;
    while (getline(fin, line))
    {
        line = Trim(line);
        if (line.empty()) continue;
        if (line == "\\data\\") { saw_data = true; n = 0; continue; }
        if (line == "\\end\\") { saw_end = true; break; }
        if (line[0] == '\\' && endswith(line, "-grams:"))
        {
            string number = line.substr(1, line.size() - 8);
            char* end = NULL;
            long parsed = strtol(number.c_str(), &end, 10);
            if (end == number.c_str() || *end != '\0' || parsed <= 0 ||
                parsed > numeric_limits<int>::max())
                throw runtime_error("Invalid ARPA section: " + line);
            n = static_cast<int>(parsed);
            continue;
        }
        if (n == 0 || n > order) continue;

        // ARPA permits tabs or spaces between fields.
        vector<string> fields;
        Split(line, fields);
        if (fields.size() != static_cast<size_t>(n + 1) &&
            fields.size() != static_cast<size_t>(n + 2))
            throw runtime_error("Malformed ARPA n-gram: " + line);

        string gram, prefix;
        for (int i = 1; i <= n; ++i)
        {
            if (i > 1) gram += " ";
            gram += fields[i];
        }
        GetFirstNWords(gram, n - 1, prefix);
        const string& token = fields[n];
        float probability = ReadLog10(fields[0], true);
        if (!m_ngrams_map[n-1][prefix].insert(make_pair(token, probability)).second)
            throw runtime_error("Duplicate ARPA n-gram: " + gram);
        ++loaded[n-1];

        // This weight belongs to the FULL n-gram as a future context.
        // It must not be added to the probability of that n-gram itself.
        if (n < order && fields.size() == static_cast<size_t>(n + 2))
            m_backoff_weights[gram] = ReadLog10(fields[n+1], false);
    }

    if (fin.bad() || !saw_data || !saw_end)
        throw runtime_error("Incomplete or invalid ARPA language model: " + ngramFile);
    for (int i = 0; i < order; ++i)
    {
        if (loaded[i] == 0)
            throw runtime_error("Missing requested ARPA n-gram order: " + to_string(i + 1));
        cout << i + 1 << "/" << order << " finished." << endl;
    }

    // Retain the original unknown-token floor if the model has no <unk>.
    const TokenMap& unigrams = m_ngrams_map[0].find("")->second;
    TokenMap::const_iterator unknown = unigrams.find("<unk>");
    if (unknown != unigrams.end()) m_unk_prob = unknown->second;
}

string Ngram::NormalizePrefix(const string& prefix) const
{
    vector<string> words;
    Split(prefix, words);
    string result;
    size_t limit = static_cast<size_t>(m_order - 1);
    size_t start = words.size() > limit ? words.size() - limit : 0;
    for (size_t i = start; i < words.size(); ++i)
    {
        if (!result.empty()) result += " ";
        result += words[i];
    }
    return result;
}

float Ngram::BackoffWeight(const string& context) const
{
    map<string, float>::const_iterator it = m_backoff_weights.find(context);
    // An omitted ARPA backoff weight is log2(1) = 0.
    return it == m_backoff_weights.end() ? 0.0f : it->second;
}

float Ngram::LookupProbability(const string& prefix, const string& token,
                               bool use_backoff) const
{
    int n = CountWords(prefix);
    const ContextMap& contexts = m_ngrams_map.at(n);
    ContextMap::const_iterator context = contexts.find(prefix);
    if (context != contexts.end())
    {
        TokenMap::const_iterator found = context->second.find(token);
        if (found != context->second.end()) return found->second;
    }

    if (!use_backoff || n == 0) return m_unk_prob;

    string shorter;
    GetLastNWords(prefix, n - 1, shorter);
    // Recursively shorten the context and accumulate the weights in log2 space.
    return BackoffWeight(prefix) + LookupProbability(shorter, token, true);
}

float Ngram::GetProbability(const string& prefix, const string& token,
                            const bool use_backoff)
{
    return CheckedLogProbability(LookupProbability(NormalizePrefix(prefix), token,
                                                   use_backoff));
}

bool Ngram::GetCandidates(const string& prefix, const bool use_backoff,
                          vector<Word>& candidates)
{
    candidates.clear();
    string context = NormalizePrefix(prefix);
    float accumulated = 0.0f;
    while (true)
    {
        int n = CountWords(context);
        const ContextMap& contexts = m_ngrams_map.at(n);
        ContextMap::const_iterator found = contexts.find(context);
        if (found != contexts.end() && !found->second.empty())
        {
            for (TokenMap::const_iterator it = found->second.begin();
                 it != found->second.end(); ++it)
            {
                float logp = CheckedLogProbability(accumulated + it->second);
                candidates.push_back(Word(it->first, static_cast<float>(pow(2.0, logp))));
            }
            sort(candidates.rbegin(), candidates.rend());
            if (m_beam_size > 0 && candidates.size() > static_cast<size_t>(m_beam_size))
                candidates.resize(m_beam_size);
            return true;
        }
        // Preserve the legacy suggestion policy: fall back only if the
        // context has no candidates. Entropy uses token-specific backoff above.
        if (!use_backoff || n == 0) return false;
        accumulated += BackoffWeight(context);
        string shorter;
        GetLastNWords(context, n - 1, shorter);
        context = shorter;
    }
}
