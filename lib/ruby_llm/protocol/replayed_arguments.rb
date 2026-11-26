# frozen_string_literal: true

module RubyLLM
  class Protocol
    # Replayed provider content keeps the argument text of calls that were
    # not a JSON object, and some providers reject such a request. These
    # helpers swap that text for empty arguments. +empty+ may be a callable
    # that takes the entry, for content whose entries spell empty
    # arguments differently.
    module ReplayedArguments # :nodoc:
      module_function

      def malformed_call_ids(message)
        message.tool_calls.filter_map { |call| call.provider_call_id if call.malformed_arguments? }
      end

      def blank(entries, message, id:, arguments:, empty:)
        ids = malformed_call_ids(message)
        return entries if ids.empty? || !entries.is_a?(Array)

        entries.map do |entry|
          next entry unless entry.is_a?(Hash) && entry.key?(arguments)
          next entry unless Array(id).any? { |key| ids.include?(entry[key]) }

          entry.merge(arguments => empty_arguments(empty, entry))
        end
      end

      def empty_arguments(empty, entry)
        empty.respond_to?(:call) ? empty.call(entry) : empty
      end
    end
  end
end
