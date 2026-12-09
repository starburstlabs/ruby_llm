# frozen_string_literal: true

module RubyLLM
  module Providers
    class Bedrock
      # The OpenAI Responses API on the bedrock-runtime endpoint, which
      # serves closed-weight OpenAI GPT cross-Region inference profiles with
      # explicit prompt caching that Converse does not offer them.
      class Responses < Protocols::Responses
        # bedrock-runtime refuses the code interpreter, file search, and image
        # generation tools, and MCP servers by URL. AWS Web Search opens pages
        # itself, so :web_fetch sends it too.
        SERVER_TOOL_ALIASES = Protocols::Responses::SERVER_TOOL_ALIASES.slice(:web_search).merge(
          web_fetch: { tool: { type: 'web_search' } }
        ).freeze

        def completion_url
          'openai/v1/responses'
        end

        def provider_file_references?
          false
        end

        def server_tool_aliases
          SERVER_TOOL_ALIASES
        end

        # Bedrock Runtime accepts { type: "tool_search" } with HTTP 200 but
        # strips defer_loading and eagerly exposes every tool, so Chat brings
        # its own search for deferred tools.
        def tool_search?
          false
        end

        # Bedrock Runtime refuses http and https image URLs, so remote images
        # travel inline as data URIs.
        def render_image(image, image_url: image.for_llm, **)
          super
        end

        private

        # Bedrock can echo the foundation model instead of the inference
        # profile that was called, which pricing and the transcript follow.
        def parse_response_model_id(_response)
          @model.id
        end

        # Converse returns GPT reasoning as a redactedContent blob, which
        # this API refuses as invalid encrypted reasoning.
        def own_signature(message)
          super unless message.raw_reasoning.is_a?(Hash) && message.raw_reasoning.key?('converse')
        end
      end
    end
  end
end
